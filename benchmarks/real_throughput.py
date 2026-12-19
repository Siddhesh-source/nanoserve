"""Measure continuous versus static batching with a real Hugging Face model."""

import argparse
import csv
import gc
import time
from math import ceil
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import matplotlib.pyplot as plt
import torch

from nanoserve.cache import KVCacheConfig, PagedKVCache
from nanoserve.engine import HuggingFaceBackend, PrefillDecodeScheduler
from nanoserve.model import Model, load_model

PROMPTS = (
    "Explain why memory bandwidth matters during autoregressive decoding.",
    "Give three practical ways to make a Python service easier to debug.",
    "Compare static batching and continuous batching in one paragraph.",
    "What is the purpose of a key value cache in a transformer model?",
    "Describe a careful method for measuring GPU inference latency.",
    "Explain the difference between throughput and time to first token.",
    "Why can variable length requests waste memory in contiguous caches?",
    "Give a short example of a fair queueing policy.",
)


def _cuda_sync(device: str) -> None:
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()


def _cache_for_model(
    model: Model, batch_size: int, max_prompt_tokens: int, max_new_tokens: int
) -> PagedKVCache:
    config = model.config
    block_size = 16
    num_kv_heads = getattr(config, "num_key_value_heads", config.num_attention_heads)
    max_tokens = max_prompt_tokens + max_new_tokens
    num_blocks = ceil(batch_size * max_tokens / block_size) + batch_size
    cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        block_size=block_size,
        num_layers=config.num_hidden_layers,
        num_kv_heads=num_kv_heads,
        head_dim=config.hidden_size // config.num_attention_heads,
        dtype=next(model.model.parameters()).dtype,
        device=model.device,
    )
    return PagedKVCache(cache_config)


def _run_until_done(
    scheduler: PrefillDecodeScheduler, backend: HuggingFaceBackend
) -> None:
    while scheduler.waiting_count or scheduler.running_count:
        scheduler.step(backend)


def _warm_up_model(model: Model) -> None:
    """Pay one-time CUDA/model kernel costs before timed measurements."""

    input_ids = torch.ones((1, 2), device=model.device, dtype=torch.long)
    with torch.no_grad():
        model.model(input_ids=input_ids, use_cache=False)
    _cuda_sync(model.device)


def _run_policy(
    model: Model,
    prompts: Sequence[Tuple[int, ...]],
    max_new_tokens: int,
    batch_size: int,
    continuous: bool,
) -> Dict[str, float]:
    max_prompt_tokens = max(len(prompt) for prompt in prompts)
    cache = _cache_for_model(model, batch_size, max_prompt_tokens, max_new_tokens)
    backend = HuggingFaceBackend(model, cache)
    _cuda_sync(model.device)
    if torch.device(model.device).type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()

    if continuous:
        scheduler = PrefillDecodeScheduler(cache, batch_size, prefill_budget_tokens=512)
        for index, prompt in enumerate(prompts):
            scheduler.submit(prompt, max_new_tokens, request_id=f"request-{index}")
        _run_until_done(scheduler, backend)
        metrics = dict(scheduler.metrics())
    else:
        metrics = {
            "generated_tokens": 0.0,
            "completed_requests": 0.0,
            "p95_ttft_ms": 0.0,
            "median_queue_ms": 0.0,
            "batch_utilization": 0.0,
        }
        utilizations = []
        for offset in range(0, len(prompts), batch_size):
            group = prompts[offset : offset + batch_size]
            scheduler = PrefillDecodeScheduler(
                cache, batch_size, prefill_budget_tokens=512
            )
            for index, prompt in enumerate(group):
                scheduler.submit(
                    prompt, max_new_tokens, request_id=f"request-{offset + index}"
                )
            _run_until_done(scheduler, backend)
            group_metrics = scheduler.metrics()
            metrics["generated_tokens"] += group_metrics["generated_tokens"]
            metrics["completed_requests"] += group_metrics["completed_requests"]
            metrics["p95_ttft_ms"] = max(
                metrics["p95_ttft_ms"], group_metrics["p95_ttft_ms"]
            )
            metrics["median_queue_ms"] = max(
                metrics["median_queue_ms"], group_metrics["median_queue_ms"]
            )
            utilizations.append(group_metrics["batch_utilization"])
        metrics["batch_utilization"] = sum(utilizations) / len(utilizations)

    _cuda_sync(model.device)
    elapsed = time.perf_counter() - started
    generated_tokens = metrics.get("generated_tokens", 0.0)
    peak_memory = (
        torch.cuda.max_memory_allocated() / 2**20
        if torch.device(model.device).type == "cuda"
        else 0.0
    )
    metrics.update(
        {
            "elapsed_seconds": elapsed,
            "tokens_per_second": generated_tokens / elapsed if elapsed else 0.0,
            "peak_gpu_memory_mb": peak_memory,
        }
    )
    del backend, cache
    gc.collect()
    if torch.device(model.device).type == "cuda":
        torch.cuda.empty_cache()
    return metrics


def run_real_benchmark(
    model_name: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    device: str = "cuda",
    max_new_tokens: int = 8,
    sequence_counts: Iterable[int] = (1, 4, 16, 32),
    batch_size: int = 4,
    dtype: torch.dtype = torch.float16,
) -> List[Dict[str, float]]:
    """Run the real-model comparison at each requested concurrency level."""

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if batch_size <= 0 or max_new_tokens <= 0:
        raise ValueError("batch_size and max_new_tokens must be positive")
    model = load_model(model_name, device=device, dtype=dtype)
    _warm_up_model(model)
    tokenizer = model.tokenizer
    results: List[Dict[str, float]] = []
    for sequence_count in sequence_counts:
        prompts = tuple(
            tuple(
                tokenizer.encode(PROMPTS[index % len(PROMPTS)], add_special_tokens=True)
            )
            for index in range(sequence_count)
        )
        continuous = _run_policy(
            model, prompts, max_new_tokens, batch_size, continuous=True
        )
        static = _run_policy(
            model, prompts, max_new_tokens, batch_size, continuous=False
        )
        results.append(
            {
                "sequence_count": float(sequence_count),
                "continuous_tokens_per_second": continuous["tokens_per_second"],
                "static_tokens_per_second": static["tokens_per_second"],
                "continuous_ttft_ms": continuous.get("p95_ttft_ms", 0.0),
                "static_ttft_ms": static.get("p95_ttft_ms", 0.0),
                "continuous_queue_ms": continuous.get("median_queue_ms", 0.0),
                "static_queue_ms": static.get("median_queue_ms", 0.0),
                "continuous_batch_utilization": continuous.get(
                    "batch_utilization", 0.0
                ),
                "static_batch_utilization": static.get("batch_utilization", 0.0),
                "continuous_peak_gpu_memory_mb": continuous["peak_gpu_memory_mb"],
                "static_peak_gpu_memory_mb": static["peak_gpu_memory_mb"],
                "speedup": (
                    continuous["tokens_per_second"] / static["tokens_per_second"]
                    if static["tokens_per_second"]
                    else 0.0
                ),
            }
        )
    return results


def write_outputs(results: List[Dict[str, float]], output_dir: Path) -> None:
    """Write real-model benchmark data and a throughput comparison chart."""

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "real_continuous_batching.csv").open(
        "w", newline="", encoding="utf-8"
    ) as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    counts = [row["sequence_count"] for row in results]
    plt.figure(figsize=(8, 5))
    plt.plot(
        counts,
        [row["continuous_tokens_per_second"] for row in results],
        marker="o",
        label="Continuous batching",
    )
    plt.plot(
        counts,
        [row["static_tokens_per_second"] for row in results],
        marker="o",
        label="Static batching",
    )
    plt.xlabel("Concurrent requests")
    plt.ylabel("Real model tokens per second")
    plt.title("Real-model continuous versus static batching")
    plt.xticks(counts)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "real_continuous_batching.png", dpi=160)
    plt.close()


def main() -> None:
    """Run the real-model benchmark from the command line."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    results = run_real_benchmark(
        model_name=args.model,
        device=args.device,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
    )
    write_outputs(results, args.output_dir)
    for row in results:
        print(
            f"{int(row['sequence_count']):2d} requests: "
            f"continuous={row['continuous_tokens_per_second']:.2f} tok/s, "
            f"static={row['static_tokens_per_second']:.2f} tok/s, "
            f"speedup={row['speedup']:.2f}x, "
            f"continuous p95 TTFT={row['continuous_ttft_ms']:.2f} ms"
        )


if __name__ == "__main__":
    main()

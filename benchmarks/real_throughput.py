"""Measure real-model batching with randomized repeated trials."""

import argparse
import csv
import gc
import random
import time
from math import ceil, sqrt
from pathlib import Path
from statistics import mean, stdev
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
    return PagedKVCache(
        KVCacheConfig(
            num_blocks=num_blocks,
            block_size=block_size,
            num_layers=config.num_hidden_layers,
            num_kv_heads=num_kv_heads,
            head_dim=config.hidden_size // config.num_attention_heads,
            dtype=next(model.model.parameters()).dtype,
            device=model.device,
        )
    )


def _run_until_done(scheduler: PrefillDecodeScheduler, backend: HuggingFaceBackend) -> None:
    while scheduler.waiting_count or scheduler.running_count:
        scheduler.step(backend)


def _warm_up_model(model: Model) -> None:
    """Pay one-time CUDA/model kernel costs before every timed policy run."""

    input_ids = torch.ones((1, 2), device=model.device, dtype=torch.long)
    with torch.no_grad():
        model.model(input_ids=input_ids, use_cache=False)
    _cuda_sync(model.device)


def _percentile(values: Sequence[float], percentile: float) -> float:
    """Return a nearest-rank percentile for a non-empty sequence."""

    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, ceil(percentile * len(ordered)) - 1))
    return ordered[index]


def _run_policy(
    model: Model,
    prompts: Sequence[Tuple[int, ...]],
    max_new_tokens: int,
    batch_size: int,
    continuous: bool,
) -> Tuple[Dict[str, float], List[Dict[str, object]]]:
    """Run one policy and return aggregate metrics plus request events."""

    max_prompt_tokens = max(len(prompt) for prompt in prompts)
    cache = _cache_for_model(model, batch_size, max_prompt_tokens, max_new_tokens)
    backend = HuggingFaceBackend(model, cache)
    _warm_up_model(model)
    if torch.device(model.device).type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    all_events: List[Dict[str, object]] = []

    if continuous:
        scheduler = PrefillDecodeScheduler(cache, batch_size, prefill_budget_tokens=512)
        for index, prompt in enumerate(prompts):
            scheduler.submit(
                prompt,
                max_new_tokens,
                request_id=f"request-{index}",
                enqueued_at=started,
            )
        _run_until_done(scheduler, backend)
        metrics = dict(scheduler.metrics())
        all_events.extend(scheduler.event_records())
    else:
        metrics = {
            "generated_tokens": 0.0,
            "completed_requests": 0.0,
            "p95_ttft_ms": 0.0,
            "median_queue_ms": 0.0,
            "batch_utilization": 0.0,
        }
        utilizations: List[float] = []
        for offset in range(0, len(prompts), batch_size):
            group = prompts[offset : offset + batch_size]
            scheduler = PrefillDecodeScheduler(cache, batch_size, prefill_budget_tokens=512)
            for index, prompt in enumerate(group):
                scheduler.submit(
                    prompt,
                    max_new_tokens,
                    request_id=f"request-{offset + index}",
                    enqueued_at=started,
                )
            _run_until_done(scheduler, backend)
            group_metrics = scheduler.metrics()
            metrics["generated_tokens"] += group_metrics["generated_tokens"]
            metrics["completed_requests"] += group_metrics["completed_requests"]
            utilizations.append(group_metrics["batch_utilization"])
            all_events.extend(scheduler.event_records())
        metrics["batch_utilization"] = mean(utilizations) if utilizations else 0.0

    ttft_values = [float(event["ttft_ms"]) for event in all_events if event["ttft_ms"] is not None]
    queue_values = [
        float(event["queue_ms"]) for event in all_events if event["queue_ms"] is not None
    ]
    metrics["p95_ttft_ms"] = _percentile(ttft_values, 0.95)
    metrics["median_queue_ms"] = _percentile(queue_values, 0.50)

    _cuda_sync(model.device)
    elapsed = time.perf_counter() - started
    peak_memory = (
        torch.cuda.max_memory_allocated() / 2**20
        if torch.device(model.device).type == "cuda"
        else 0.0
    )
    metrics.update(
        {
            "elapsed_seconds": elapsed,
            "tokens_per_second": metrics["generated_tokens"] / elapsed if elapsed else 0.0,
            "peak_gpu_memory_mb": peak_memory,
        }
    )
    del backend, cache
    gc.collect()
    if torch.device(model.device).type == "cuda":
        torch.cuda.empty_cache()
    return metrics, all_events


def _ci95(values: Sequence[float]) -> float:
    """Return a normal-approximation 95% confidence half-width."""

    if len(values) < 2:
        return 0.0
    return 1.96 * stdev(values) / sqrt(len(values))


def run_real_benchmark(
    model_name: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    device: str = "cuda",
    max_new_tokens: int = 32,
    sequence_counts: Iterable[int] = (1, 4, 16, 32),
    batch_size: int = 4,
    repetitions: int = 5,
    seed: int = 42,
    dtype: torch.dtype = torch.float16,
) -> Tuple[List[Dict[str, float]], List[Dict[str, object]], List[Dict[str, object]]]:
    """Run randomized repeated real-model trials and return all evidence tables."""

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if batch_size <= 0 or max_new_tokens <= 0 or repetitions <= 0:
        raise ValueError("batch_size, max_new_tokens, and repetitions must be positive")
    model = load_model(model_name, device=device, dtype=dtype)
    tokenizer = model.tokenizer
    rng = random.Random(seed)
    summaries: List[Dict[str, float]] = []
    trials: List[Dict[str, object]] = []
    events: List[Dict[str, object]] = []

    for sequence_count in sequence_counts:
        prompts = tuple(
            tuple(tokenizer.encode(PROMPTS[index % len(PROMPTS)], add_special_tokens=True))
            for index in range(sequence_count)
        )
        policy_values: Dict[str, List[float]] = {"continuous": [], "static": []}
        policy_ttft: Dict[str, List[float]] = {"continuous": [], "static": []}
        for repetition in range(repetitions):
            order = ["continuous", "static"]
            rng.shuffle(order)
            run_results: Dict[str, Dict[str, float]] = {}
            for policy in order:
                metrics, request_events = _run_policy(
                    model,
                    prompts,
                    max_new_tokens,
                    batch_size,
                    continuous=policy == "continuous",
                )
                run_results[policy] = metrics
                policy_values[policy].append(metrics["tokens_per_second"])
                policy_ttft[policy].append(metrics["p95_ttft_ms"])
                for event in request_events:
                    events.append(
                        {
                            "sequence_count": sequence_count,
                            "repetition": repetition,
                            "policy": policy,
                            **event,
                        }
                    )
            for policy, metrics in run_results.items():
                trials.append(
                    {
                        "sequence_count": sequence_count,
                        "repetition": repetition,
                        "policy_order": ">".join(order),
                        "policy": policy,
                        "tokens_per_second": metrics["tokens_per_second"],
                        "p95_ttft_ms": metrics["p95_ttft_ms"],
                        "median_queue_ms": metrics["median_queue_ms"],
                        "batch_utilization": metrics["batch_utilization"],
                        "peak_gpu_memory_mb": metrics["peak_gpu_memory_mb"],
                    }
                )

        continuous = policy_values["continuous"]
        static = policy_values["static"]
        continuous_median = sorted(continuous)[len(continuous) // 2]
        static_median = sorted(static)[len(static) // 2]
        summaries.append(
            {
                "sequence_count": float(sequence_count),
                "continuous_tokens_per_second": mean(continuous),
                "static_tokens_per_second": mean(static),
                "continuous_median_tokens_per_second": continuous_median,
                "static_median_tokens_per_second": static_median,
                "continuous_ci95_tokens_per_second": _ci95(continuous),
                "static_ci95_tokens_per_second": _ci95(static),
                "continuous_p95_ttft_ms": mean(policy_ttft["continuous"]),
                "static_p95_ttft_ms": mean(policy_ttft["static"]),
                "speedup": (continuous_median / static_median if static_median else 0.0),
            }
        )
    return summaries, trials, events


def _write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_outputs(
    summaries: List[Dict[str, float]],
    trials: List[Dict[str, object]],
    events: List[Dict[str, object]],
    output_dir: Path,
) -> None:
    """Write summary, trial, request-event CSVs, and a summary chart."""

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / "real_continuous_batching.csv", summaries)
    _write_csv(output_dir / "real_continuous_batching_trials.csv", trials)
    _write_csv(output_dir / "real_continuous_batching_events.csv", events)

    counts = [row["sequence_count"] for row in summaries]
    plt.figure(figsize=(8, 5))
    plt.errorbar(
        counts,
        [row["continuous_median_tokens_per_second"] for row in summaries],
        yerr=[row["continuous_ci95_tokens_per_second"] for row in summaries],
        marker="o",
        capsize=4,
        label="Continuous batching",
    )
    plt.errorbar(
        counts,
        [row["static_median_tokens_per_second"] for row in summaries],
        yerr=[row["static_ci95_tokens_per_second"] for row in summaries],
        marker="o",
        capsize=4,
        label="Static batching",
    )
    plt.xlabel("Concurrent requests")
    plt.ylabel("Real model tokens per second")
    plt.title("Real-model batching with 95% confidence intervals")
    plt.xticks(counts)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "real_continuous_batching.png", dpi=160)
    plt.close()


def main() -> None:
    """Run the repeated real-model benchmark from the command line."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sequence-counts", type=int, nargs="+", default=[1, 4, 16, 32])
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    summaries, trials, events = run_real_benchmark(
        model_name=args.model,
        device=args.device,
        max_new_tokens=args.max_new_tokens,
        sequence_counts=tuple(args.sequence_counts),
        batch_size=args.batch_size,
        repetitions=args.repetitions,
        seed=args.seed,
    )
    write_outputs(summaries, trials, events, args.output_dir)
    for row in summaries:
        print(
            f"{int(row['sequence_count']):2d} requests: "
            f"continuous={row['continuous_median_tokens_per_second']:.2f} tok/s, "
            f"static={row['static_median_tokens_per_second']:.2f} tok/s, "
            f"speedup={row['speedup']:.2f}x, "
            f"continuous p95 TTFT={row['continuous_p95_ttft_ms']:.2f} ms"
        )


if __name__ == "__main__":
    main()

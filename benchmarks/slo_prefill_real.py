"""TinyLlama CUDA concurrency matrix for dynamic prefill policies."""

import argparse
import csv
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch

from nanoserve.cache import KVCacheConfig, PagedKVCache
from nanoserve.engine import HuggingFaceBackend, PrefillDecodeScheduler
from nanoserve.model import Model, load_model


def _make_cache(model: Model, blocks: int) -> PagedKVCache:
    """Create a cache sized for the concurrency matrix."""

    config = model.config
    kv_heads = getattr(config, "num_key_value_heads", config.num_attention_heads)
    head_dim = config.hidden_size // config.num_attention_heads
    return PagedKVCache(
        KVCacheConfig(
            blocks,
            16,
            config.num_hidden_layers,
            kv_heads,
            head_dim,
            dtype=next(model.model.parameters()).dtype,
            device=model.device,
        )
    )


def _run_case(
    model: Model,
    prompts: List[Tuple[int, ...]],
    policy: str,
) -> Dict[str, float | int | str]:
    """Run one synchronized real-model concurrency case."""

    concurrency = len(prompts)
    cache = _make_cache(model, 1024)
    scheduler = PrefillDecodeScheduler(
        cache,
        max_batch_size=concurrency,
        prefill_budget_tokens=64,
        prefill_policy=policy,
        prefill_chunk_size=8,
        adaptive_short_threshold=8,
        adaptive_slo_wait_steps=1,
        adaptive_slo_max_concurrency=16,
    )
    for index, prompt in enumerate(prompts):
        scheduler.submit(prompt, 2, request_id=f"request-{index}")
    backend = HuggingFaceBackend(model, cache, use_direct_attention=False)
    torch.cuda.synchronize()
    started = time.perf_counter()
    while scheduler.waiting_count or scheduler.running_count:
        scheduler.step(backend)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    metrics = scheduler.metrics()
    return {
        "concurrency": concurrency,
        "policy": policy,
        "throughput_tokens_per_second": metrics["generated_tokens"] / elapsed,
        "p50_ttft_ms": metrics["p50_ttft_ms"],
        "p95_ttft_ms": metrics["p95_ttft_ms"],
        "p99_ttft_ms": metrics["p99_ttft_ms"],
        "median_queue_ms": metrics["median_queue_ms"],
        "p95_inter_token_ms": metrics["p95_inter_token_ms"],
        "p95_prefill_wait_steps": metrics["p95_prefill_wait_steps"],
        "batch_utilization": metrics["batch_utilization"],
        "gpu_memory_mb": torch.cuda.max_memory_allocated() / 1024**2,
    }


def run(
    model_name: str,
    output: Path,
    warmups: int = 1,
    repetitions: int = 3,
) -> Path:
    """Run the synchronized TinyLlama 1/4/16/32 concurrency matrix."""

    if not torch.cuda.is_available():
        raise RuntimeError("SLO prefill CUDA benchmark requires CUDA")
    model = load_model(model_name, device="cuda", dtype=torch.float16)
    seed_tokens = tuple(model.encode("Explain how a compiler works.")[0].tolist())
    prompts_by_concurrency: Dict[int, List[Tuple[int, ...]]] = {}
    for concurrency in (1, 4, 16, 32):
        prompts_by_concurrency[concurrency] = [
            tuple((seed_tokens * math.ceil(length / len(seed_tokens)))[:length])
            for index in range(concurrency)
            for length in (8 if index % 2 else 128,)
        ]
    rows: List[Dict[str, float | int | str]] = []
    policies = ("insertion", "fair", "adaptive", "slo_adaptive")
    for concurrency, prompts in prompts_by_concurrency.items():
        for policy in policies:
            for _ in range(warmups):
                _run_case(model, prompts, policy)
            for repetition in range(repetitions):
                rows.append(
                    {
                        "repetition": repetition + 1,
                        **_run_case(model, prompts, policy),
                    }
                )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return output


def main() -> None:
    """Parse arguments and run the real CUDA matrix."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    parser.add_argument("--output", type=Path, default=Path("results/slo_prefill_real.csv"))
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repetitions", type=int, default=3)
    args = parser.parse_args()
    print(run(args.model, args.output, args.warmups, args.repetitions))


if __name__ == "__main__":
    main()

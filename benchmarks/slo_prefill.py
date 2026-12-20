"""Synthetic concurrency matrix for dynamic SLO-aware prefill policies."""

import argparse
import csv
from pathlib import Path
from time import perf_counter
from typing import Dict, List, Tuple

from nanoserve.cache import KVCacheConfig, PagedKVCache
from nanoserve.engine import ModelBatchItem, PrefillDecodeScheduler


class _BenchmarkBackend:
    """Deterministic backend used to isolate scheduler behavior."""

    def prefill(self, batch: Tuple[ModelBatchItem, ...]) -> None:
        """Accept prefill batches without model execution noise."""

    def decode(self, batch: Tuple[ModelBatchItem, ...]) -> Dict[str, int]:
        """Emit one deterministic token per decode request."""

        return {item.request_id: 0 for item in batch}

    def release(self, request_id: str) -> None:
        """Match the integrated backend lifecycle contract."""


def _run_case(concurrency: int, policy: str) -> Dict[str, float | int | str]:
    """Run one mixed concurrency case with a deterministic backend."""

    cache = PagedKVCache(KVCacheConfig(2048, 16, 1, 1, 2))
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
    for index in range(concurrency):
        prompt_length = 8 if index % 2 else 128
        scheduler.submit(tuple(range(prompt_length)), 2, request_id=f"request-{index}")
    backend = _BenchmarkBackend()
    started = perf_counter()
    while scheduler.waiting_count or scheduler.running_count:
        scheduler.step(backend)
    elapsed = perf_counter() - started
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
        "gpu_memory_mb": 0.0,
    }


def run(output: Path) -> Path:
    """Run the synthetic 1/4/16/32 concurrency policy matrix."""

    rows: List[Dict[str, float | int | str]] = [
        _run_case(concurrency, policy)
        for concurrency in (1, 4, 16, 32)
        for policy in ("insertion", "fair", "adaptive", "slo_adaptive")
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return output


def main() -> None:
    """Parse arguments and write the policy matrix CSV."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("results/slo_prefill.csv"))
    args = parser.parse_args()
    print(run(args.output))


if __name__ == "__main__":
    main()

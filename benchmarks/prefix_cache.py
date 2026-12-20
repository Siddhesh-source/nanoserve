"""Measure prompt-token work avoided by complete-block prefix reuse.

This is a deterministic scheduler-policy benchmark. It intentionally does not
claim model TTFT or GPU throughput: the backend records prefill work without
running transformer weights. Use the real-model benchmark for serving claims.
"""

import argparse
import csv
import time
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Tuple

import matplotlib.pyplot as plt
import torch

from nanoserve.cache import KVCacheConfig, PagedKVCache
from nanoserve.engine import ModelBatchItem, PrefillDecodeScheduler


class CountingBackend:
    """Record scheduler work while returning one deterministic decode token."""

    def __init__(self) -> None:
        self.prefilled_tokens = 0

    def prefill(self, batch: Tuple[ModelBatchItem, ...]) -> None:
        """Count tokens sent to the prefill backend."""

        self.prefilled_tokens += sum(len(item.token_ids) for item in batch)

    def decode(self, batch: Tuple[ModelBatchItem, ...]) -> Mapping[str, int]:
        """Return a non-EOS token for every decode item."""

        return {item.request_id: 0 for item in batch}

    def release(self, request_id: str) -> None:
        """Provide the backend lifecycle hook required by the scheduler."""


def _run_workload(request_count: int, use_prefix: bool) -> Tuple[int, float, int]:
    """Run one cold or warm workload and return work, elapsed time, and hits."""

    block_size = 4
    prefix = tuple(range(12))
    prompt = prefix + (12, 13, 14, 15)
    cache = PagedKVCache(
        KVCacheConfig(
            num_blocks=256,
            block_size=block_size,
            num_layers=1,
            num_kv_heads=1,
            head_dim=2,
            dtype=torch.float32,
        )
    )
    if use_prefix:
        cache.allocate_sequence("seed", num_tokens=len(prefix))
        cache.register_prefix("seed", prefix)
        cache.release_sequence("seed")

    scheduler = PrefillDecodeScheduler(
        cache, max_batch_size=request_count, prefill_budget_tokens=512
    )
    for index in range(request_count):
        scheduler.submit(prompt, 1, request_id=f"request-{index}")
    backend = CountingBackend()
    started = time.perf_counter()
    while scheduler.waiting_count or scheduler.running_count:
        scheduler.step(backend)
    elapsed_ms = (time.perf_counter() - started) * 1000
    cold_tokens = len(prompt) * request_count
    return backend.prefilled_tokens, elapsed_ms, cold_tokens - backend.prefilled_tokens


def run_prefix_benchmark(
    sequence_counts: Iterable[int] = (1, 4, 16, 32), repetitions: int = 3
) -> List[Dict[str, float]]:
    """Compare cold and warm prompt work for repeated shared prefixes."""

    if repetitions <= 0:
        raise ValueError("repetitions must be positive")
    results: List[Dict[str, float]] = []
    for request_count in sequence_counts:
        cold_runs = [_run_workload(request_count, False) for _ in range(repetitions)]
        warm_runs = [_run_workload(request_count, True) for _ in range(repetitions)]
        cold = cold_runs[len(cold_runs) // 2]
        warm = warm_runs[len(warm_runs) // 2]
        results.append(
            {
                "sequence_count": float(request_count),
                "cold_prefill_tokens": float(cold[0]),
                "warm_prefill_tokens": float(warm[0]),
                "reused_prefix_tokens": float(warm[2]),
                "prompt_work_reduction": float(warm[2] / cold[0]),
                "cold_elapsed_ms": cold[1],
                "warm_elapsed_ms": warm[1],
            }
        )
    return results


def write_outputs(results: List[Dict[str, float]], output_dir: Path) -> None:
    """Write raw prefix-cache measurements and a work-reduction chart."""

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "prefix_cache_policy.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    counts = [row["sequence_count"] for row in results]
    plt.figure(figsize=(8, 5))
    plt.plot(
        counts,
        [row["cold_prefill_tokens"] for row in results],
        marker="o",
        label="Cold",
    )
    plt.plot(
        counts,
        [row["warm_prefill_tokens"] for row in results],
        marker="o",
        label="Prefix hit",
    )
    plt.xlabel("Concurrent sequences")
    plt.ylabel("Prefill tokens sent to backend")
    plt.title("Prefix caching: prompt work avoided")
    plt.xticks(counts)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "prefix_cache_policy.png", dpi=160)
    plt.close()


def main() -> None:
    """Run the prefix-cache policy benchmark and write artifacts."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--repetitions", type=int, default=3)
    args = parser.parse_args()
    results = run_prefix_benchmark(repetitions=args.repetitions)
    write_outputs(results, args.output_dir)
    for row in results:
        print(
            f"{int(row['sequence_count']):2d} sequences: "
            f"cold={int(row['cold_prefill_tokens'])} tokens, "
            f"warm={int(row['warm_prefill_tokens'])} tokens, "
            f"reused={int(row['reused_prefix_tokens'])} tokens"
        )


if __name__ == "__main__":
    main()

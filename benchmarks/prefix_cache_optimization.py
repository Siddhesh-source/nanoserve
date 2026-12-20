"""Measure exact prefix lookup scaling before and after the optimization layer."""

import argparse
import csv
import time
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib.pyplot as plt
import torch

from nanoserve.cache import KVCacheConfig, PagedKVCache


def _linear_lookup(cache: PagedKVCache, tokens: Tuple[int, ...]) -> int:
    """Reference the old entry-scan algorithm for a controlled comparison."""

    best = 0
    for entry in cache._prefix_entries.values():  # noqa: SLF001 - benchmark reference
        if len(entry.tokens) <= len(tokens) and tokens[: len(entry.tokens)] == entry.tokens:
            best = max(best, len(entry.tokens))
    return best


def _timed(function, repetitions: int) -> float:
    """Return median lookup time in microseconds."""

    samples = []
    for _ in range(repetitions):
        started = time.perf_counter_ns()
        function()
        samples.append((time.perf_counter_ns() - started) / 1000)
    return sorted(samples)[len(samples) // 2]


def run_lookup_benchmark(
    entry_counts: Iterable[int] = (64, 256, 1024), repetitions: int = 200
) -> List[Dict[str, float]]:
    """Compare linear and block-step lookup over increasing entry counts."""

    if repetitions <= 0:
        raise ValueError("repetitions must be positive")
    results = []
    for entry_count in entry_counts:
        cache = PagedKVCache(KVCacheConfig(entry_count + 1, 4, 1, 1, 2, dtype=torch.float32))
        query = (entry_count, entry_count + 1, entry_count + 2, entry_count + 3)
        for index in range(entry_count):
            prefix = (index, index + 1, index + 2, index + 3)
            cache.allocate_sequence(str(index), num_tokens=4)
            cache.register_prefix(str(index), prefix)
            cache.release_sequence(str(index))
        optimized_us = _timed(lambda: cache._longest_prefix(query), repetitions)  # noqa: SLF001
        linear_us = _timed(lambda: _linear_lookup(cache, query), repetitions)
        results.append(
            {
                "entry_count": float(entry_count),
                "linear_lookup_us": linear_us,
                "optimized_lookup_us": optimized_us,
                "speedup": linear_us / optimized_us,
            }
        )
    return results


def write_outputs(results: List[Dict[str, float]], output_dir: Path) -> None:
    """Write lookup measurements and a scaling chart."""

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "prefix_cache_lookup.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    counts = [row["entry_count"] for row in results]
    plt.figure(figsize=(8, 5))
    plt.plot(
        counts,
        [row["linear_lookup_us"] for row in results],
        marker="o",
        label="Linear scan",
    )
    plt.plot(
        counts,
        [row["optimized_lookup_us"] for row in results],
        marker="o",
        label="Block-step map",
    )
    plt.xlabel("Prefix entries")
    plt.ylabel("Median lookup time (microseconds)")
    plt.title("Prefix lookup scaling")
    plt.xscale("log", base=2)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "prefix_cache_lookup.png", dpi=160)
    plt.close()


def main() -> None:
    """Run the prefix lookup scaling benchmark."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--repetitions", type=int, default=200)
    args = parser.parse_args()
    results = run_lookup_benchmark(repetitions=args.repetitions)
    write_outputs(results, args.output_dir)
    for row in results:
        print(
            f"{int(row['entry_count']):4d} entries: "
            f"linear={row['linear_lookup_us']:.2f}us, "
            f"optimized={row['optimized_lookup_us']:.2f}us, "
            f"speedup={row['speedup']:.2f}x"
        )


if __name__ == "__main__":
    main()

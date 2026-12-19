"""Measure continuous batching against fixed static batches."""

import argparse
import csv
import time
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib.pyplot as plt

from nanoserve.scheduler import (
    ContinuousBatchScheduler,
    SequenceSnapshot,
    SequenceStatus,
)


class SyntheticBatchStep:
    """Deterministic CPU work model used to compare scheduling policies."""

    def __init__(self, base_work: int = 2_000, per_sequence_work: int = 300) -> None:
        self.base_work = base_work
        self.per_sequence_work = per_sequence_work

    def __call__(self, batch: Tuple[SequenceSnapshot, ...]) -> Dict[str, int]:
        """Perform work proportional to the physical batch width."""

        work = self.base_work + self.per_sequence_work * len(batch)
        accumulator = 0
        for index in range(work):
            accumulator = (accumulator + index * 17 + len(batch)) % 1_000_003
        if accumulator < 0:  # Keep the computation observable to the interpreter.
            raise RuntimeError("unreachable synthetic benchmark state")
        return {sequence.request_id: 1 for sequence in batch}


def workload_lengths(request_count: int) -> Tuple[int, ...]:
    """Return deterministic, uneven generation lengths for a workload."""

    return tuple(4 + (index * 7 % 29) for index in range(request_count))


def run_continuous(
    request_count: int, batch_size: int, step: SyntheticBatchStep
) -> float:
    """Run a workload with continuous admission and return elapsed seconds."""

    scheduler = ContinuousBatchScheduler(max_batch_size=batch_size)
    for index, length in enumerate(workload_lengths(request_count)):
        scheduler.submit((index,), length, request_id=f"request-{index}")
    started = time.perf_counter()
    while scheduler.waiting_count or scheduler.running_count:
        scheduler.step(step)
    return time.perf_counter() - started


def run_static(request_count: int, batch_size: int, step: SyntheticBatchStep) -> float:
    """Run fixed batches that wait for their slowest member."""

    lengths = workload_lengths(request_count)
    started = time.perf_counter()
    for offset in range(0, request_count, batch_size):
        group = lengths[offset : offset + batch_size]
        snapshots = tuple(
            SequenceSnapshot(
                request_id=f"request-{offset + index}",
                prompt_tokens=(offset + index,),
                generated_tokens=(),
                max_new_tokens=length,
                eos_token_id=None,
                status=SequenceStatus.RUNNING,
            )
            for index, length in enumerate(group)
        )
        for _ in range(max(group)):
            step(snapshots)
    return time.perf_counter() - started


def run_throughput_benchmark(
    sequence_counts: Iterable[int] = (1, 4, 16, 32),
    batch_size: int = 4,
    repetitions: int = 3,
) -> List[Dict[str, float]]:
    """Measure tokens per second for both scheduling policies."""

    if batch_size <= 0 or repetitions <= 0:
        raise ValueError("batch_size and repetitions must be positive")
    results: List[Dict[str, float]] = []
    for request_count in sequence_counts:
        token_count = sum(workload_lengths(request_count))
        continuous_times = [
            run_continuous(request_count, batch_size, SyntheticBatchStep())
            for _ in range(repetitions)
        ]
        static_times = [
            run_static(request_count, batch_size, SyntheticBatchStep())
            for _ in range(repetitions)
        ]
        continuous_seconds = sorted(continuous_times)[len(continuous_times) // 2]
        static_seconds = sorted(static_times)[len(static_times) // 2]
        continuous_tps = token_count / continuous_seconds
        static_tps = token_count / static_seconds
        results.append(
            {
                "sequence_count": float(request_count),
                "continuous_tokens_per_second": continuous_tps,
                "static_tokens_per_second": static_tps,
                "continuous_seconds": continuous_seconds,
                "static_seconds": static_seconds,
                "speedup": continuous_tps / static_tps,
            }
        )
    return results


def write_outputs(results: List[Dict[str, float]], output_dir: Path) -> None:
    """Write throughput data and a continuous-versus-static chart."""

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "continuous_batching_throughput.csv").open(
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
    plt.xlabel("Concurrent sequences")
    plt.ylabel("Synthetic tokens per second")
    plt.title("Continuous versus static batching throughput")
    plt.xticks(counts)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "continuous_batching_throughput.png", dpi=160)
    plt.close()


def main() -> None:
    """Run the throughput benchmark and write its artifacts."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--repetitions", type=int, default=3)
    args = parser.parse_args()
    results = run_throughput_benchmark(
        batch_size=args.batch_size, repetitions=args.repetitions
    )
    write_outputs(results, args.output_dir)
    for row in results:
        print(
            f"{int(row['sequence_count']):2d} sequences: "
            f"continuous={row['continuous_tokens_per_second']:.1f} tok/s, "
            f"static={row['static_tokens_per_second']:.1f} tok/s, "
            f"speedup={row['speedup']:.2f}x"
        )


if __name__ == "__main__":
    main()

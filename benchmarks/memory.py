"""Compare padded contiguous KV storage with block-paged storage."""

import argparse
import csv
from math import ceil
from pathlib import Path
from typing import Dict, Iterable, List

import matplotlib.pyplot as plt
import numpy as np


def kv_bytes(
    token_slots: int,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    bytes_per_element: int,
) -> int:
    """Calculate bytes for keys and values across token slots."""

    return token_slots * num_layers * num_kv_heads * head_dim * bytes_per_element * 2


def run_memory_benchmark(
    sequence_counts: Iterable[int] = (1, 4, 16, 32),
    max_sequence_length: int = 2048,
    block_size: int = 16,
    num_layers: int = 24,
    num_kv_heads: int = 16,
    head_dim: int = 64,
    bytes_per_element: int = 2,
    seed: int = 42,
) -> List[Dict[str, float]]:
    """Estimate memory for variable-length batches using both layouts."""

    if bytes_per_element not in (2, 4):
        raise ValueError("bytes_per_element must be 2 or 4")
    if max_sequence_length <= 0 or block_size <= 0:
        raise ValueError("max_sequence_length and block_size must be positive")

    rng = np.random.default_rng(seed)
    results: List[Dict[str, float]] = []
    for sequence_count in sequence_counts:
        lengths = rng.integers(1, max_sequence_length + 1, size=sequence_count)
        naive_slots = sequence_count * max_sequence_length
        paged_slots = sum(
            ceil(int(length) / block_size) * block_size for length in lengths
        )
        naive_bytes = kv_bytes(
            naive_slots, num_layers, num_kv_heads, head_dim, bytes_per_element
        )
        paged_bytes = kv_bytes(
            paged_slots, num_layers, num_kv_heads, head_dim, bytes_per_element
        )
        results.append(
            {
                "sequence_count": float(sequence_count),
                "naive_mb": naive_bytes / 2**20,
                "paged_mb": paged_bytes / 2**20,
                "reduction_percent": (1 - paged_bytes / naive_bytes) * 100,
                "token_slots_naive": float(naive_slots),
                "token_slots_paged": float(paged_slots),
            }
        )
    return results


def write_outputs(results: List[Dict[str, float]], output_dir: Path) -> None:
    """Write benchmark rows as CSV and a comparison chart as PNG."""

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "paged_kv_memory.csv").open(
        "w", newline="", encoding="utf-8"
    ) as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    counts = [row["sequence_count"] for row in results]
    plt.figure(figsize=(8, 5))
    plt.plot(
        counts,
        [row["naive_mb"] for row in results],
        marker="o",
        label="Naive contiguous",
    )
    plt.plot(
        counts, [row["paged_mb"] for row in results], marker="o", label="Paged KV cache"
    )
    plt.xlabel("Concurrent sequences")
    plt.ylabel("Reserved KV memory (MiB)")
    plt.title("Naive versus paged KV cache memory")
    plt.xticks(counts)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "paged_kv_memory.png", dpi=160)
    plt.close()


def main() -> None:
    """Run the memory benchmark and write its artifacts."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--max-sequence-length", type=int, default=2048)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    results = run_memory_benchmark(
        max_sequence_length=args.max_sequence_length,
        block_size=args.block_size,
        seed=args.seed,
    )
    write_outputs(results, args.output_dir)
    for row in results:
        print(
            f"{int(row['sequence_count']):2d} sequences: "
            f"naive={row['naive_mb']:.1f} MiB, paged={row['paged_mb']:.1f} MiB, "
            f"reduction={row['reduction_percent']:.1f}%"
        )


if __name__ == "__main__":
    main()

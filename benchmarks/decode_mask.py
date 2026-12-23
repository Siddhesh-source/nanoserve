"""Benchmark decode attention-mask construction before and after vectorization."""

import argparse
import json
import time
from pathlib import Path
from statistics import median
from typing import Dict, List, Tuple

import torch


def _parse_ints(value: str) -> Tuple[int, ...]:
    """Parse a comma-separated list of positive integers."""

    values = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    if not values or any(item <= 0 for item in values):
        raise ValueError("expected a comma-separated list of positive integers")
    return values


def _legacy_mask(lengths: List[int]) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build a mask and positions with the pre-optimization row loop."""

    max_length = max(lengths)
    mask = torch.zeros((len(lengths), max_length + 1), dtype=torch.long)
    positions = torch.empty((len(lengths), 1), dtype=torch.long)
    for row, length in enumerate(lengths):
        mask[row, :length] = 1
        mask[row, max_length] = 1
        positions[row, 0] = length
    return mask, positions


def _vectorized_mask(lengths: List[int]) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build a mask and positions using tensor operations."""

    max_length = max(lengths)
    length_tensor = torch.tensor(lengths, dtype=torch.long)
    positions = torch.arange(max_length + 1, dtype=torch.long)
    mask = (positions.unsqueeze(0) < length_tensor.unsqueeze(1)).to(dtype=torch.long)
    mask[:, max_length] = 1
    return mask, length_tensor.unsqueeze(1)


def _run_case(
    batch_size: int, repetitions: int, warmups: int
) -> Dict[str, float | int]:
    """Measure one deterministic batch-size case and verify exact equality."""

    lengths = [8 + ((index * 7) % 25) for index in range(batch_size)]
    assert torch.equal(_legacy_mask(lengths)[0], _vectorized_mask(lengths)[0])
    assert torch.equal(_legacy_mask(lengths)[1], _vectorized_mask(lengths)[1])
    for _ in range(warmups):
        _legacy_mask(lengths)
        _vectorized_mask(lengths)
    legacy_times = []
    vectorized_times = []
    for _ in range(repetitions):
        started = time.perf_counter()
        for _ in range(20):
            _legacy_mask(lengths)
        legacy_times.append((time.perf_counter() - started) / 20)
        started = time.perf_counter()
        for _ in range(20):
            _vectorized_mask(lengths)
        vectorized_times.append((time.perf_counter() - started) / 20)
    legacy_median = median(legacy_times)
    vectorized_median = median(vectorized_times)
    return {
        "batch_size": batch_size,
        "legacy_median_ms": legacy_median * 1000,
        "vectorized_median_ms": vectorized_median * 1000,
        "improvement_percent": (1 - vectorized_median / legacy_median) * 100,
    }


def main() -> None:
    """Run the CPU microbenchmark and optionally save JSON evidence."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-sizes", default="1,4,16,32")
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--repetitions", type=int, default=20)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows = [
        _run_case(batch_size, args.repetitions, args.warmups)
        for batch_size in _parse_ints(args.batch_sizes)
    ]
    result = {
        "hardware": "CPU",
        "dtype": "int64",
        "warmups": args.warmups,
        "repetitions": args.repetitions,
        "rows": rows,
        "evidence_class": "microbenchmark",
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for row in rows:
        print(
            f"batch={row['batch_size']:>2} legacy={row['legacy_median_ms']:.4f} ms "
            f"vectorized={row['vectorized_median_ms']:.4f} ms "
            f"improvement={row['improvement_percent']:.1f}%"
        )


if __name__ == "__main__":
    main()

"""Compare scalar and batched paged-KV writes."""

import argparse
from statistics import median
from time import perf_counter

import torch

from nanoserve.cache import KVCacheConfig, PagedKVCache


def _run(batch_size: int, repetitions: int, batched: bool) -> float:
    """Measure one cache-write strategy and return the median elapsed time."""

    samples = []
    for _ in range(repetitions):
        cache = PagedKVCache(
            KVCacheConfig(
                num_blocks=batch_size * 2,
                block_size=16,
                num_layers=1,
                num_kv_heads=8,
                head_dim=16,
                dtype=torch.float32,
            )
        )
        sequence_ids = tuple(f"request-{row}" for row in range(batch_size))
        for sequence_id in sequence_ids:
            cache.allocate_sequence(sequence_id, num_tokens=2)
        keys = torch.randn(batch_size, 1, 8, 16)
        values = torch.randn_like(keys)
        started = perf_counter()
        if batched:
            cache.write_batch(sequence_ids, 0, (1,) * batch_size, keys, values)
        else:
            for row, sequence_id in enumerate(sequence_ids):
                cache.write(sequence_id, 0, 1, keys[row], values[row])
        samples.append((perf_counter() - started) * 1000)
    return median(samples)


def main() -> None:
    """Print scalar versus batched write timings for a CPU microbenchmark."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-sizes", default="1,4,16,32")
    parser.add_argument("--repetitions", type=int, default=9)
    args = parser.parse_args()
    for batch_size in (int(value) for value in args.batch_sizes.split(",")):
        scalar_ms = _run(batch_size, args.repetitions, batched=False)
        batched_ms = _run(batch_size, args.repetitions, batched=True)
        improvement = 100 * (scalar_ms - batched_ms) / scalar_ms if scalar_ms else 0.0
        print(
            f"batch={batch_size} scalar_ms={scalar_ms:.4f} "
            f"batched_ms={batched_ms:.4f} improvement_pct={improvement:.1f}"
        )


if __name__ == "__main__":
    main()

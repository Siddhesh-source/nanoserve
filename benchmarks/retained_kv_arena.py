"""Microbenchmark batched retained-KV appends against per-request copies."""

import argparse
import json
from time import perf_counter
from typing import Dict, List, Tuple

import torch

from nanoserve.engine.backend import _ArenaRetainedPast, _RetainedPast, _RetainedPastArena
from nanoserve.speculative import LegacyPast


def _make_past(layers: int, heads: int, length: int, head_dim: int) -> LegacyPast:
    return tuple(
        (
            torch.randn(1, heads, length, head_dim),
            torch.randn(1, heads, length, head_dim),
        )
        for _ in range(layers)
    )


def _measure(batch_size: int, repetitions: int, warmup: int) -> Dict[str, float | int]:
    layers, heads, length, head_dim, capacity = 22, 2, 128, 64, 136
    past = _make_past(layers, heads, length, head_dim)
    current = tuple(
        (
            torch.randn(batch_size, heads, 1, head_dim),
            torch.randn(batch_size, heads, 1, head_dim),
        )
        for _ in range(layers)
    )
    legacy_handles = [_RetainedPast(past, capacity) for _ in range(batch_size)]
    arena = _RetainedPastArena(past, batch_size * capacity)
    arena_handles: List[_ArenaRetainedPast] = [
        arena.reserve(past, capacity) for _ in range(batch_size)
    ]
    updates: List[Tuple[_ArenaRetainedPast, LegacyPast, int]] = [
        (
            handle,
            tuple((keys[row : row + 1], values[row : row + 1]) for keys, values in current),
            length,
        )
        for row, handle in enumerate(arena_handles)
    ]

    for _ in range(warmup):
        for handle, update, _ in updates:
            handle.length = length
            handle.arena.append_batch([(handle, update, length)])
        for handle in legacy_handles:
            handle.length = length
            handle.append(tuple((keys[:1], values[:1]) for keys, values in current), length)

    started = perf_counter()
    for _ in range(repetitions):
        for handle in legacy_handles:
            handle.length = length
            handle.append(tuple((keys[:1], values[:1]) for keys, values in current), length)
    legacy_ms = (perf_counter() - started) * 1000 / repetitions

    started = perf_counter()
    for _ in range(repetitions):
        for handle in arena_handles:
            handle.length = length
        arena.append_batch(updates)
    arena_ms = (perf_counter() - started) * 1000 / repetitions
    return {
        "batch_size": batch_size,
        "repetitions": repetitions,
        "legacy_ms": legacy_ms,
        "arena_ms": arena_ms,
        "speedup": legacy_ms / arena_ms if arena_ms else 0.0,
        "arena_bytes": arena.allocated_bytes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 4, 16, 32])
    parser.add_argument("--repetitions", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=3)
    args = parser.parse_args()
    print(
        json.dumps(
            {
                "device": "cpu",
                "results": [
                    _measure(batch_size, args.repetitions, args.warmup)
                    for batch_size in args.batch_sizes
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

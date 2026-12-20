"""Compare insertion-order and fair chunked prefill scheduling."""

import argparse
import csv
from pathlib import Path
from time import perf_counter
from typing import Dict, List, Tuple, cast

from nanoserve.cache import KVCacheConfig, PagedKVCache
from nanoserve.engine import ModelBatchItem, PrefillDecodeScheduler


class _BenchmarkBackend:
    """Deterministic backend used to isolate scheduler policy behavior."""

    def prefill(self, batch: Tuple[ModelBatchItem, ...]) -> None:
        """Accept prefill chunks without adding model execution noise."""

    def decode(self, batch: Tuple[ModelBatchItem, ...]) -> Dict[str, int]:
        """Emit one deterministic token per decode request."""

        return {item.request_id: 0 for item in batch}

    def release(self, request_id: str) -> None:
        """Match the integrated backend lifecycle contract."""


def _run_policy(
    policy: str,
    long_prompt_tokens: int,
    short_prompt_tokens: int,
    prefill_budget_tokens: int,
    prefill_chunk_size: int,
    adaptive_short_threshold: int | None = None,
) -> Dict[str, float | int | str]:
    """Run one mixed long/short workload under one scheduler policy."""

    cache = PagedKVCache(KVCacheConfig(512, 8, 1, 1, 2))
    scheduler = PrefillDecodeScheduler(
        cache,
        max_batch_size=2,
        prefill_budget_tokens=prefill_budget_tokens,
        prefill_policy=policy,
        prefill_chunk_size=prefill_chunk_size,
        adaptive_short_threshold=adaptive_short_threshold,
    )
    scheduler.submit(tuple(range(long_prompt_tokens)), 2, request_id="long")
    scheduler.submit(tuple(range(short_prompt_tokens)), 2, request_id="short")
    backend = _BenchmarkBackend()
    started = perf_counter()
    steps = 0
    while scheduler.waiting_count or scheduler.running_count:
        scheduler.step(backend)
        steps += 1
    elapsed_ms = (perf_counter() - started) * 1000
    metrics = scheduler.metrics()
    events = {event["request_id"]: event for event in scheduler.event_records()}
    short_event = events["short"]
    threshold_label: int | str = (
        adaptive_short_threshold if adaptive_short_threshold is not None else "default"
    )
    return {
        "policy": policy,
        "long_prompt_tokens": long_prompt_tokens,
        "short_prompt_tokens": short_prompt_tokens,
        "prefill_budget_tokens": prefill_budget_tokens,
        "prefill_chunk_size": prefill_chunk_size,
        "adaptive_short_threshold": threshold_label,
        "scheduler_steps": steps,
        "elapsed_ms": elapsed_ms,
        "p95_ttft_ms": metrics["p95_ttft_ms"],
        "p95_inter_token_ms": metrics["p95_inter_token_ms"],
        "p95_prefill_wait_steps": metrics["p95_prefill_wait_steps"],
        "short_ttft_ms": cast(float, short_event["ttft_ms"]),
        "prefill_chunks": metrics["prefill_chunks"],
    }


def run(
    output: Path,
    long_prompt_tokens: int = 1024,
    short_prompt_tokens: int = 8,
    prefill_budget_tokens: int = 64,
    prefill_chunk_size: int = 16,
) -> Path:
    """Run all prefill policies on the documented mixed workload and write CSV."""

    if long_prompt_tokens <= short_prompt_tokens:
        raise ValueError("long_prompt_tokens must exceed short_prompt_tokens")
    rows: List[Dict[str, float | int | str]] = []
    for policy in ("insertion", "fair"):
        rows.append(
            _run_policy(
                policy,
                long_prompt_tokens,
                short_prompt_tokens,
                prefill_budget_tokens,
                prefill_chunk_size,
            )
        )
    for threshold in (None, 4, 8, 16):
        rows.append(
            _run_policy(
                "adaptive",
                long_prompt_tokens,
                short_prompt_tokens,
                prefill_budget_tokens,
                prefill_chunk_size,
                threshold,
            )
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return output


def main() -> None:
    """Parse benchmark arguments and write the policy comparison CSV."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("results/chunked_prefill.csv"))
    parser.add_argument("--long-prompt-tokens", type=int, default=1024)
    parser.add_argument("--short-prompt-tokens", type=int, default=8)
    parser.add_argument("--prefill-budget-tokens", type=int, default=64)
    parser.add_argument("--prefill-chunk-size", type=int, default=16)
    args = parser.parse_args()
    print(
        run(
            args.output,
            args.long_prompt_tokens,
            args.short_prompt_tokens,
            args.prefill_budget_tokens,
            args.prefill_chunk_size,
        )
    )


if __name__ == "__main__":
    main()

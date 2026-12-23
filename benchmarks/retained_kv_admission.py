"""Measure fixed-budget admission pressure with a real retained-KV backend."""

import argparse
import csv
import gc
import json
import time
from pathlib import Path
from statistics import median
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import torch

from nanoserve.cache import KVCacheConfig, PagedKVCache
from nanoserve.engine import HuggingFaceBackend, PrefillDecodeScheduler
from nanoserve.model import Model, load_model


def _prompt_tokens(model: Model, target_length: int) -> Tuple[int, ...]:
    """Create a deterministic tokenized prompt of the requested length."""

    seed = tuple(int(token) for token in model.encode("Explain fixed-budget KV admission.")[0])
    return (seed * ((target_length + len(seed) - 1) // len(seed)))[:target_length]


def _cache_for_model(
    model: Model, concurrency: int, prompt_tokens: int, max_new_tokens: int
) -> PagedKVCache:
    """Allocate paged capacity for the complete request set."""

    config = model.config
    num_kv_heads = getattr(config, "num_key_value_heads", config.num_attention_heads)
    capacity = concurrency * (prompt_tokens + max_new_tokens)
    blocks = (capacity + 15) // 16 + concurrency
    return PagedKVCache(
        KVCacheConfig(
            blocks,
            16,
            config.num_hidden_layers,
            num_kv_heads,
            config.hidden_size // config.num_attention_heads,
            dtype=next(model.model.parameters()).dtype,
            device=model.device,
        )
    )


def _run_case(
    model: Model,
    concurrency: int,
    prompt_tokens: int,
    max_new_tokens: int,
    budget_slots: int | None,
    reservation_policy: str,
    repetition: int,
) -> Dict[str, Any]:
    """Run one unbounded, worst-case, or incremental admission cell."""

    prompt = _prompt_tokens(model, prompt_tokens)
    cache = _cache_for_model(model, concurrency, prompt_tokens, max_new_tokens)
    backend = HuggingFaceBackend(model, cache, use_direct_attention=False, reuse_model_past=True)
    budget_bytes = None
    if budget_slots is not None:
        budget_bytes = backend.retained_model_past_bytes_for_tokens(
            (prompt_tokens + max_new_tokens) * budget_slots
        )
    scheduler = PrefillDecodeScheduler(
        cache,
        max_batch_size=concurrency,
        prefill_budget_tokens=concurrency * prompt_tokens,
        prefill_policy="insertion",
        prefill_chunk_size=prompt_tokens,
        max_retained_model_past_bytes=budget_bytes,
        retained_model_past_reservation_policy=reservation_policy,
    )
    for index in range(concurrency):
        scheduler.submit(prompt, max_new_tokens, request_id=f"admission-{index}")

    peak_waiting = 0
    peak_running = 0
    peak_reserved = 0
    peak_retained = 0
    started = time.perf_counter()
    while scheduler.waiting_count or scheduler.running_count:
        scheduler.step(backend)
        metrics = scheduler.metrics()
        peak_waiting = max(peak_waiting, scheduler.waiting_count)
        peak_running = max(peak_running, scheduler.running_count)
        peak_reserved = max(peak_reserved, int(metrics["reserved_retained_model_past_bytes"]))
        peak_retained = max(peak_retained, backend.retained_model_past_bytes)
    if torch.device(model.device).type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    metrics = scheduler.metrics()
    cache.clear_prefix_cache()
    cleanup_ok = int(cache.allocated_blocks == 0 and cache.logical_tokens == 0)
    row = {
        "mode": reservation_policy if budget_slots is not None else "unbounded",
        "budget_slots": budget_slots or 0,
        "budget_bytes": budget_bytes or 0,
        "repetition": repetition,
        "concurrency": concurrency,
        "prompt_tokens": prompt_tokens,
        "max_new_tokens": max_new_tokens,
        "throughput_tokens_per_second": metrics["generated_tokens"] / elapsed,
        "p95_ttft_ms": metrics["p95_ttft_ms"],
        "p95_inter_token_ms": metrics["p95_inter_token_ms"],
        "completed_requests": int(metrics["completed_requests"]),
        "peak_waiting_requests": peak_waiting,
        "peak_running_requests": peak_running,
        "peak_reserved_retained_model_past_bytes": peak_reserved,
        "peak_retained_model_past_bytes": peak_retained,
        "retained_model_past_evictions": backend.retained_model_past_evictions,
        "cleanup_ok": cleanup_ok,
    }
    del backend, scheduler, cache
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return row


def run_benchmark(
    model_name: str,
    device: str,
    prompt_tokens: int,
    max_new_tokens: int,
    concurrencies: Iterable[int],
    budget_slots: int,
    warmups: int,
    repetitions: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Run fixed-budget and unbounded admission on the same real-model workload."""

    if not torch.cuda.is_available() and device == "cuda":
        raise RuntimeError("retained KV admission benchmark requires CUDA")
    model = load_model(
        model_name, device=device, dtype=torch.float16 if device == "cuda" else torch.float32
    )
    rows: List[Dict[str, Any]] = []
    for concurrency in concurrencies:
        for slots, policy in (
            (None, "worst_case"),
            (budget_slots, "worst_case"),
            (budget_slots, "incremental"),
        ):
            for _ in range(warmups):
                _run_case(model, concurrency, prompt_tokens, max_new_tokens, slots, policy, 0)
            for repetition in range(1, repetitions + 1):
                rows.append(
                    _run_case(
                        model,
                        concurrency,
                        prompt_tokens,
                        max_new_tokens,
                        slots,
                        policy,
                        repetition,
                    )
                )
    return rows, {
        "model": model_name,
        "device": device,
        "dtype": "float16" if device == "cuda" else "float32",
        "prompt_tokens": prompt_tokens,
        "max_new_tokens": max_new_tokens,
        "concurrencies": list(concurrencies),
        "budget_slots": budget_slots,
        "warmups": warmups,
        "repetitions": repetitions,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "unavailable",
    }


def _write_outputs(rows: Sequence[Dict[str, Any]], metadata: Dict[str, Any], output: Path) -> None:
    """Write raw JSON, CSV, and a pressure chart."""

    output.parent.mkdir(parents=True, exist_ok=True)
    output.with_suffix(".json").write_text(
        json.dumps({"metadata": metadata, "rows": rows}, indent=2), encoding="utf-8"
    )
    with output.with_suffix(".csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    concurrencies = sorted({int(row["concurrency"]) for row in rows})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for mode, label in (
        ("unbounded", "unbounded"),
        ("worst_case", "worst-case budget"),
        ("incremental", "incremental budget"),
    ):
        throughput = []
        waiting = []
        for concurrency in concurrencies:
            samples = [
                row
                for row in rows
                if row["mode"] == mode and int(row["concurrency"]) == concurrency
            ]
            throughput.append(median(row["throughput_tokens_per_second"] for row in samples))
            waiting.append(median(row["peak_waiting_requests"] for row in samples))
        axes[0].plot(concurrencies, throughput, marker="o", label=label)
        axes[1].plot(concurrencies, waiting, marker="o", label=label)
    axes[0].set(xlabel="Concurrent requests", ylabel="Generated tokens/s")
    axes[1].set(xlabel="Concurrent requests", ylabel="Peak waiting requests")
    for axis in axes:
        axis.grid(True, alpha=0.25)
        axis.legend()
    fig.tight_layout()
    fig.savefig(output.with_suffix(".png"), dpi=140)
    plt.close(fig)


def main() -> None:
    """Parse options and run the admission-pressure benchmark."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--prompt-tokens", type=int, default=128)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--concurrencies", default="1,4,16,32")
    parser.add_argument("--budget-slots", type=int, default=4)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path("results/retained_kv_admission"))
    args = parser.parse_args()
    concurrencies = tuple(int(value) for value in args.concurrencies.split(","))
    rows, metadata = run_benchmark(
        args.model,
        args.device,
        args.prompt_tokens,
        args.max_new_tokens,
        concurrencies,
        args.budget_slots,
        args.warmups,
        args.repetitions,
    )
    _write_outputs(rows, metadata, args.output)
    for mode in ("unbounded", "worst_case", "incremental"):
        for concurrency in concurrencies:
            values = [
                row["throughput_tokens_per_second"]
                for row in rows
                if row["mode"] == mode and row["concurrency"] == concurrency
            ]
            print(mode, concurrency, round(median(values), 2), "tok/s")


if __name__ == "__main__":
    main()

"""Measure retained model-KV capacity trade-offs on a real GPU model."""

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
    """Create a deterministic tokenized real-model prompt of a target length."""

    seed = tuple(int(token) for token in model.encode("Explain paged KV cache capacity.")[0])
    repeated = (seed * ((target_length + len(seed) - 1) // len(seed)))[:target_length]
    return repeated


def _cache_for_model(
    model: Model, concurrency: int, prompt_tokens: int, max_new_tokens: int
) -> PagedKVCache:
    """Allocate enough paged capacity for one benchmark cell."""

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
    reuse_model_past: bool,
    repetition: int,
    retained_arena_min_batch_size: int = 10_000,
    decode_path: str = "generic",
) -> Dict[str, Any]:
    """Run one scheduler cell and return capacity and serving metrics."""

    prompt = _prompt_tokens(model, prompt_tokens)
    cache = _cache_for_model(model, concurrency, prompt_tokens, max_new_tokens)
    scheduler = PrefillDecodeScheduler(
        cache,
        max_batch_size=concurrency,
        prefill_budget_tokens=concurrency * prompt_tokens,
        prefill_policy="insertion",
        prefill_chunk_size=prompt_tokens,
    )
    for index in range(concurrency):
        scheduler.submit(prompt, max_new_tokens, request_id=f"capacity-{index}")
    backend = HuggingFaceBackend(
        model,
        cache,
        use_direct_attention=decode_path != "generic",
        use_direct_llama=decode_path != "generic",
        use_direct_triton=decode_path == "direct_triton",
        reuse_model_past=reuse_model_past,
        append_model_past=reuse_model_past,
        retained_arena_min_batch_size=retained_arena_min_batch_size,
    )
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    peak_retained_bytes = 0
    started = time.perf_counter()
    while scheduler.waiting_count or scheduler.running_count:
        scheduler.step(backend)
        peak_retained_bytes = max(peak_retained_bytes, backend.retained_model_past_bytes)
    if torch.device(model.device).type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    metrics = scheduler.metrics()
    paged_bytes = cache.allocated_blocks * cache.config.block_size
    paged_bytes *= cache.config.num_layers * cache.config.num_kv_heads
    paged_bytes *= (
        cache.config.head_dim * torch.tensor([], dtype=cache.config.dtype).element_size() * 2
    )
    cache.clear_prefix_cache()
    cleanup_ok = int(cache.allocated_blocks == 0 and cache.logical_tokens == 0)
    row = {
        "mode": "retained_model_past" if reuse_model_past else "paged_reconstruction",
        "repetition": repetition,
        "concurrency": concurrency,
        "prompt_tokens": prompt_tokens,
        "max_new_tokens": max_new_tokens,
        "throughput_tokens_per_second": metrics["generated_tokens"] / elapsed,
        "p95_ttft_ms": metrics["p95_ttft_ms"],
        "p95_inter_token_ms": metrics["p95_inter_token_ms"],
        "peak_retained_model_past_bytes": peak_retained_bytes,
        "paged_cache_storage_bytes": paged_bytes,
        "peak_cuda_allocated_bytes": (
            torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0
        ),
        "admission_failures": 0,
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
    warmups: int,
    repetitions: int,
    retained_arena_min_batch_size: int = 10_000,
    decode_path: str = "generic",
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Run both capacity modes over an identical real-model workload."""

    if not torch.cuda.is_available() and device == "cuda":
        raise RuntimeError("retained KV capacity benchmark requires CUDA")
    model = load_model(
        model_name, device=device, dtype=torch.float16 if device == "cuda" else torch.float32
    )
    rows: List[Dict[str, Any]] = []
    for concurrency in concurrencies:
        for reuse in (False, True):
            for _ in range(warmups):
                _run_case(
                    model,
                    concurrency,
                    prompt_tokens,
                    max_new_tokens,
                    reuse,
                    0,
                    retained_arena_min_batch_size,
                    decode_path,
                )
            for repetition in range(1, repetitions + 1):
                rows.append(
                    _run_case(
                        model,
                        concurrency,
                        prompt_tokens,
                        max_new_tokens,
                        reuse,
                        repetition,
                        retained_arena_min_batch_size,
                        decode_path,
                    )
                )
    metadata = {
        "model": model_name,
        "device": device,
        "dtype": "float16" if device == "cuda" else "float32",
        "prompt_tokens": prompt_tokens,
        "max_new_tokens": max_new_tokens,
        "concurrencies": list(concurrencies),
        "warmups": warmups,
        "repetitions": repetitions,
        "retained_arena_min_batch_size": retained_arena_min_batch_size,
        "decode_path": decode_path,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "unavailable",
    }
    return rows, metadata


def _write_outputs(rows: Sequence[Dict[str, Any]], metadata: Dict[str, Any], output: Path) -> None:
    """Write raw JSON and CSV benchmark evidence."""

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
    for mode in ("paged_reconstruction", "retained_model_past"):
        label = "retained model past" if mode == "retained_model_past" else "paged reconstruction"
        throughput = []
        retained_mb = []
        for concurrency in concurrencies:
            samples = [
                row
                for row in rows
                if row["mode"] == mode and int(row["concurrency"]) == concurrency
            ]
            throughput.append(median(row["throughput_tokens_per_second"] for row in samples))
            retained_mb.append(
                median(row["peak_retained_model_past_bytes"] for row in samples) / 2**20
            )
        axes[0].plot(concurrencies, throughput, marker="o", label=label)
        axes[1].plot(concurrencies, retained_mb, marker="o", label=label)
    axes[0].set(xlabel="Concurrent requests", ylabel="Generated tokens/s")
    axes[1].set(xlabel="Concurrent requests", ylabel="Peak retained model KV (MiB)")
    for axis in axes:
        axis.grid(True, alpha=0.25)
        axis.legend()
    fig.tight_layout()
    fig.savefig(output.with_suffix(".png"), dpi=140)
    plt.close(fig)


def main() -> None:
    """Parse options and run the capacity benchmark."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--prompt-tokens", type=int, default=128)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--concurrencies", default="1,4,16,32")
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument(
        "--retained-arena-min-batch-size",
        type=int,
        default=10_000,
        help="Decode width that enables shared retained-KV arena promotion.",
    )
    parser.add_argument(
        "--decode-path",
        choices=("generic", "direct", "direct_triton"),
        default="generic",
    )
    parser.add_argument("--output", type=Path, default=Path("results/retained_kv_capacity"))
    args = parser.parse_args()
    concurrencies = tuple(int(value) for value in args.concurrencies.split(","))
    rows, metadata = run_benchmark(
        args.model,
        args.device,
        args.prompt_tokens,
        args.max_new_tokens,
        concurrencies,
        args.warmups,
        args.repetitions,
        args.retained_arena_min_batch_size,
        args.decode_path,
    )
    _write_outputs(rows, metadata, args.output)
    for mode in ("paged_reconstruction", "retained_model_past"):
        for concurrency in concurrencies:
            values = [
                row["throughput_tokens_per_second"]
                for row in rows
                if row["mode"] == mode and row["concurrency"] == concurrency
            ]
            print(mode, concurrency, round(median(values), 2), "tok/s")


if __name__ == "__main__":
    main()

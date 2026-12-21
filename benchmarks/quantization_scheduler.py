"""Measure quantized backends through NanoServe's real scheduler and KV cache."""

import argparse
import csv
import importlib.util
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch

from nanoserve.cache import KVCacheConfig, PagedKVCache
from nanoserve.engine import HuggingFaceBackend, PrefillDecodeScheduler
from nanoserve.model import Model, load_model
from nanoserve.quantization import QuantizedLinear, quantize_model


def _make_cache(model: Model, blocks: int = 1024) -> PagedKVCache:
    """Create a paged cache sized for the scheduler workload."""
    config = model.config
    kv_heads = getattr(config, "num_key_value_heads", config.num_attention_heads)
    head_dim = config.hidden_size // config.num_attention_heads
    return PagedKVCache(
        KVCacheConfig(
            blocks,
            16,
            config.num_hidden_layers,
            kv_heads,
            head_dim,
            dtype=next(model.model.parameters()).dtype,
            device=model.device,
        )
    )


def _set_backend(model: Model, backend: str) -> None:
    """Switch every quantized layer to one execution backend."""
    for module in model.model.modules():
        if isinstance(module, QuantizedLinear):
            module.set_backend(backend)


def _make_prompts(model: Model, concurrency: int, sequence_length: int) -> List[Tuple[int, ...]]:
    """Create deterministic, mostly shared-length prompts with distinct starts."""
    seed = tuple(model.encode("Explain how a compiler works.")[0].tolist())
    prompts: List[Tuple[int, ...]] = []
    for index in range(concurrency):
        repeated = list((seed * math.ceil(sequence_length / len(seed)))[:sequence_length])
        repeated[0] = (repeated[0] + index) % model.config.vocab_size
        prompts.append(tuple(repeated))
    return prompts


def _run_case(
    model: Model,
    prompts: List[Tuple[int, ...]],
    variant: str,
) -> Dict[str, float | int | str]:
    """Run one scheduler case and return serving and cleanup metrics."""
    concurrency = len(prompts)
    cache = _make_cache(model)
    scheduler = PrefillDecodeScheduler(
        cache,
        max_batch_size=concurrency,
        prefill_budget_tokens=concurrency * 128,
        prefill_policy="insertion",
        prefill_chunk_size=128,
    )
    for index, prompt in enumerate(prompts):
        scheduler.submit(prompt, 4, request_id=f"request-{index}")
    backend = HuggingFaceBackend(model, cache, use_direct_attention=False)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started = time.perf_counter()
    while scheduler.waiting_count or scheduler.running_count:
        scheduler.step(backend)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    metrics = scheduler.metrics()
    cache.clear_prefix_cache()
    cleanup_ok = int(
        scheduler.waiting_count == 0
        and scheduler.running_count == 0
        and cache.allocated_blocks == 0
    )
    return {
        "variant": variant,
        "concurrency": concurrency,
        "throughput_tokens_per_second": metrics["generated_tokens"] / elapsed,
        "p95_ttft_ms": metrics["p95_ttft_ms"],
        "p95_inter_token_ms": metrics["p95_inter_token_ms"],
        "batch_utilization": metrics["batch_utilization"],
        "gpu_memory_mb": torch.cuda.max_memory_allocated() / 1024**2,
        "allocated_kv_blocks_after": cache.allocated_blocks,
        "logical_kv_tokens_after": cache.logical_tokens,
        "cleanup_ok": cleanup_ok,
    }


def run(
    model_name: str,
    output: Path,
    warmups: int = 1,
    repetitions: int = 3,
) -> Path:
    """Run scheduler-integrated quantization variants at 1/4/16 concurrency."""
    if not torch.cuda.is_available():
        raise RuntimeError("scheduler quantization benchmark requires CUDA")
    if importlib.util.find_spec("bitsandbytes") is None:
        raise RuntimeError("install the optional quantization extra before this benchmark")
    model = load_model(model_name, device="cuda", dtype=torch.float16)
    rows: List[Dict[str, float | int | str]] = []
    for variant in ("floating_point", "portable_int8", "cuda_int8_gemm", "bitsandbytes"):
        if variant == "portable_int8":
            quantize_model(model.model)
        elif variant in {"cuda_int8_gemm", "bitsandbytes"}:
            backend_name = {
                "cuda_int8_gemm": "int8_gemm",
                "bitsandbytes": "bitsandbytes",
            }[variant]
            _set_backend(model, backend_name)
        for concurrency in (1, 4, 16):
            prompts = _make_prompts(model, concurrency, 128)
            for _ in range(warmups):
                _run_case(model, prompts, variant)
            for repetition in range(repetitions):
                rows.append(
                    {
                        "repetition": repetition + 1,
                        **_run_case(model, prompts, variant),
                    }
                )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return output


def main() -> None:
    """Parse options and run the scheduler-integrated matrix."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    parser.add_argument("--output", type=Path, default=Path("results/quantization_scheduler.csv"))
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repetitions", type=int, default=3)
    args = parser.parse_args()
    print(run(args.model, args.output, args.warmups, args.repetitions))


if __name__ == "__main__":
    main()

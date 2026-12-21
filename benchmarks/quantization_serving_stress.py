"""Stress quantized backends with staggered arrivals and long generations."""

import argparse
import csv
import importlib.util
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Tuple

import torch

from nanoserve.cache import KVCacheConfig, PagedKVCache
from nanoserve.engine import HuggingFaceBackend, PrefillDecodeScheduler
from nanoserve.model import Model, load_model
from nanoserve.quantization import QuantizedLinear, quantize_model


def _make_cache(model: Model, blocks: int = 1024) -> PagedKVCache:
    """Create a paged cache for long-output stress cases."""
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
    """Switch all quantized layers to one backend."""
    for module in model.model.modules():
        if isinstance(module, QuantizedLinear):
            module.set_backend(backend)


def _make_prompt(model: Model, request_index: int, length: int = 128) -> Tuple[int, ...]:
    """Create a deterministic prompt with a request-specific first token."""
    seed = tuple(model.encode("Explain how a compiler works.")[0].tolist())
    prompt = list((seed * math.ceil(length / len(seed)))[:length])
    prompt[0] = (prompt[0] + request_index) % model.config.vocab_size
    return tuple(prompt)


def _make_arrival_plan(concurrency: int) -> Dict[int, List[int]]:
    """Return four-request waves for the supported concurrency levels."""
    return {
        step: list(range((step // 2) * 4, min((step // 2) * 4 + 4, concurrency)))
        for step in (0, 2, 4, 6)
        if (step // 2) * 4 < concurrency
    }


class _StageTimingBackend:
    """Measure backend stage wall time without changing scheduler behavior."""

    def __init__(self, backend: Any, synchronize: bool) -> None:
        self.backend = backend
        self.synchronize = synchronize
        self.prefill_ms = 0.0
        self.decode_ms = 0.0

    def _sync(self) -> None:
        if self.synchronize:
            torch.cuda.synchronize()

    def prefill(self, batch: Tuple[Any, ...]) -> None:
        self._sync()
        started = time.perf_counter()
        self.backend.prefill(batch)
        self._sync()
        self.prefill_ms += (time.perf_counter() - started) * 1000

    def decode(self, batch: Tuple[Any, ...]) -> Mapping[str, int]:
        self._sync()
        started = time.perf_counter()
        tokens = self.backend.decode(batch)
        self._sync()
        self.decode_ms += (time.perf_counter() - started) * 1000
        return tokens

    def release(self, request_id: str) -> None:
        """Forward request cleanup to the wrapped backend."""
        self.backend.release(request_id)


def _run_case(
    model: Model,
    variant: str,
    concurrency: int,
    max_new_tokens: int,
    decode_path: str = "generic",
    profile_stages: bool = False,
) -> Dict[str, float | int | str]:
    """Replay staggered arrivals and cancellations through the scheduler."""
    cache = _make_cache(model)
    scheduler = PrefillDecodeScheduler(
        cache,
        max_batch_size=concurrency,
        prefill_budget_tokens=concurrency * 128,
        prefill_policy="insertion",
        prefill_chunk_size=128,
    )
    prompts = {index: _make_prompt(model, index) for index in range(concurrency)}
    arrival_plan = _make_arrival_plan(concurrency)
    cancel_ids = {1, 5, 9, 13}
    cancel_steps = {3, 5, 7, 9}
    submitted: set[int] = set()
    cancelled = 0
    scheduler_steps = 0
    if decode_path not in {"generic", "direct_llama"}:
        raise ValueError("decode_path must be 'generic' or 'direct_llama'")
    backend_impl = HuggingFaceBackend(
        model,
        cache,
        use_direct_attention=decode_path == "direct_llama",
        use_direct_llama=decode_path == "direct_llama",
    )
    backend = _StageTimingBackend(backend_impl, synchronize=profile_stages)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started = time.perf_counter()
    while scheduler.waiting_count or scheduler.running_count or len(submitted) < concurrency:
        if scheduler_steps >= max(64, max_new_tokens * 8):
            raise RuntimeError(
                f"scheduler did not drain stress case: variant={variant}, "
                f"concurrency={concurrency}, steps={scheduler_steps}, "
                f"waiting={scheduler.waiting_count}, running={scheduler.running_count}, "
                f"submitted={sorted(submitted)}, expected={list(range(concurrency))}"
            )
        for request_index in arrival_plan.get(scheduler_steps, []):
            request_id = f"request-{request_index}"
            scheduler.submit(
                prompts[request_index],
                max_new_tokens,
                request_id=request_id,
            )
            submitted.add(request_index)
        if scheduler_steps in cancel_steps:
            request_index = min(cancel_ids)
            cancel_ids.remove(request_index)
            request_id = f"request-{request_index}"
            if request_index in submitted:
                phase = scheduler.get_request(request_id)["phase"]
                if phase not in {"completed", "cancelled", "failed"}:
                    scheduler.cancel(request_id)
                    cancelled += 1
        if scheduler.waiting_count or scheduler.running_count:
            scheduler.step(backend)
        scheduler_steps += 1
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    metrics = scheduler.metrics()
    terminal = scheduler.event_records()
    completed = sum(record["status"] == "completed" for record in terminal)
    cache.clear_prefix_cache()
    cleanup_ok = int(
        scheduler.waiting_count == 0
        and scheduler.running_count == 0
        and cache.allocated_blocks == 0
        and cache.logical_tokens == 0
    )
    return {
        "variant": variant,
        "decode_path": decode_path,
        "profile_stages": int(profile_stages),
        "concurrency": concurrency,
        "scheduler_steps": scheduler_steps,
        "throughput_tokens_per_second": metrics["generated_tokens"] / elapsed,
        "completed_requests": completed,
        "cancelled_requests": cancelled,
        "p95_ttft_ms": metrics["p95_ttft_ms"],
        "p95_inter_token_ms": metrics["p95_inter_token_ms"],
        "batch_utilization": metrics["batch_utilization"],
        "gpu_memory_mb": torch.cuda.max_memory_allocated() / 1024**2,
        "allocated_kv_blocks_after": cache.allocated_blocks,
        "logical_kv_tokens_after": cache.logical_tokens,
        "cleanup_ok": cleanup_ok,
        "prefill_stage_ms": backend.prefill_ms,
        "decode_stage_ms": backend.decode_ms,
        "scheduler_control_ms": max(0.0, elapsed * 1000 - backend.prefill_ms - backend.decode_ms),
    }


def run(
    model_name: str,
    output: Path,
    warmups: int = 1,
    repetitions: int = 2,
    variants: Tuple[str, ...] = (
        "floating_point",
        "portable_int8",
        "cuda_int8_gemm",
        "bitsandbytes",
    ),
    concurrencies: Tuple[int, ...] = (4, 16),
    max_new_tokens: int = 8,
    decode_path: str = "generic",
    profile_stages: bool = False,
) -> Path:
    """Run stress scenarios at concurrency 4 and 16."""
    if not torch.cuda.is_available():
        raise RuntimeError("quantization serving stress requires CUDA")
    if importlib.util.find_spec("bitsandbytes") is None:
        raise RuntimeError("install the optional quantization extra before this benchmark")
    rows: List[Dict[str, float | int | str]] = []
    for variant in variants:
        model = load_model(model_name, device="cuda", dtype=torch.float16)
        if variant in {"portable_int8", "cuda_int8_gemm", "bitsandbytes"}:
            quantize_model(model.model)
        if variant in {"cuda_int8_gemm", "bitsandbytes"}:
            _set_backend(model, "int8_gemm" if variant == "cuda_int8_gemm" else variant)
        for concurrency in concurrencies:
            print(
                f"running variant={variant} concurrency={concurrency} "
                f"max_new_tokens={max_new_tokens} decode_path={decode_path} "
                f"profile_stages={profile_stages}",
                flush=True,
            )
            for _ in range(warmups):
                _run_case(
                    model,
                    variant,
                    concurrency,
                    max_new_tokens,
                    decode_path,
                    profile_stages,
                )
            for repetition in range(repetitions):
                rows.append(
                    {
                        "repetition": repetition + 1,
                        **_run_case(
                            model,
                            variant,
                            concurrency,
                            max_new_tokens,
                            decode_path,
                            profile_stages,
                        ),
                    }
                )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return output


def main() -> None:
    """Parse options and run the serving stress matrix."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    parser.add_argument(
        "--output", type=Path, default=Path("results/quantization_serving_stress.csv")
    )
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repetitions", type=int, default=2)
    parser.add_argument(
        "--variants",
        default="floating_point,portable_int8,cuda_int8_gemm,bitsandbytes",
    )
    parser.add_argument("--concurrencies", default="4,16")
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--decode-path", choices=("generic", "direct_llama"), default="generic")
    parser.add_argument("--profile-stages", action="store_true")
    args = parser.parse_args()
    variants = tuple(args.variants.split(","))
    concurrencies = tuple(int(value) for value in args.concurrencies.split(","))
    print(
        run(
            args.model,
            args.output,
            args.warmups,
            args.repetitions,
            variants,
            concurrencies,
            args.max_new_tokens,
            args.decode_path,
            args.profile_stages,
        )
    )


if __name__ == "__main__":
    main()

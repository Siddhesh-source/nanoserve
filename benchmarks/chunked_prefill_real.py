"""Real-model CUDA mixed-workload benchmark for chunked prefill policy."""

import argparse
import csv
import math
import time
from pathlib import Path
from typing import Dict, List

import torch

from nanoserve.cache import KVCacheConfig, PagedKVCache
from nanoserve.engine import HuggingFaceBackend, PrefillDecodeScheduler
from nanoserve.model import Model, load_model


def _make_cache(model: Model, blocks: int, device: str, dtype: torch.dtype) -> PagedKVCache:
    """Create a paged cache compatible with the loaded model."""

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
            dtype=dtype,
            device=torch.device(device),
        )
    )


def _run_case(
    model: Model,
    long_prompt: tuple[int, ...],
    short_prompt: tuple[int, ...],
    policy: str,
    budget: int,
    chunk_size: int,
    max_new_tokens: int,
) -> Dict[str, float | int | str]:
    """Run one policy with a real Hugging Face model and CUDA timing."""

    cache = _make_cache(model, 256, model.device, next(model.model.parameters()).dtype)
    scheduler = PrefillDecodeScheduler(
        cache,
        max_batch_size=2,
        prefill_budget_tokens=budget,
        prefill_policy=policy,
        prefill_chunk_size=chunk_size,
    )
    scheduler.submit(long_prompt, max_new_tokens, request_id="long")
    scheduler.submit(short_prompt, max_new_tokens, request_id="short")
    backend = HuggingFaceBackend(model, cache, use_direct_attention=False)
    torch.cuda.synchronize()
    started = time.perf_counter()
    while scheduler.waiting_count or scheduler.running_count:
        scheduler.step(backend)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    metrics = scheduler.metrics()
    events = {event["request_id"]: event for event in scheduler.event_records()}
    return {
        "policy": policy,
        "elapsed_ms": elapsed * 1000,
        "throughput_tokens_per_second": metrics["generated_tokens"] / elapsed,
        "p95_ttft_ms": metrics["p95_ttft_ms"],
        "p95_inter_token_ms": metrics["p95_inter_token_ms"],
        "p95_prefill_wait_steps": metrics["p95_prefill_wait_steps"],
        "short_ttft_ms": events["short"]["ttft_ms"],
        "gpu_memory_mb": torch.cuda.max_memory_allocated() / 1024**2,
    }


def run(
    model_name: str,
    output: Path,
    device: str = "cuda",
    dtype: torch.dtype = torch.float16,
    long_prompt_tokens: int = 128,
    short_prompt_tokens: int = 8,
    budget: int = 32,
    chunk_size: int = 8,
    max_new_tokens: int = 4,
    warmups: int = 1,
    repetitions: int = 3,
) -> Path:
    """Run repeated real-model comparisons and write the CSV."""

    if device != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("real chunked-prefill benchmark requires CUDA")
    torch.manual_seed(42)
    model = load_model(model_name, device=device, dtype=dtype)
    seed_tokens = tuple(model.encode("Explain how a compiler works.")[0].tolist())
    long_prompt = tuple(
        (seed_tokens * math.ceil(long_prompt_tokens / len(seed_tokens)))[:long_prompt_tokens]
    )
    short_prompt = long_prompt[:short_prompt_tokens]
    rows: List[Dict[str, float | int | str]] = []
    for policy in ("insertion", "fair", "adaptive"):
        for _ in range(warmups):
            _run_case(model, long_prompt, short_prompt, policy, budget, chunk_size, max_new_tokens)
        for repetition in range(repetitions):
            rows.append(
                {
                    "repetition": repetition + 1,
                    **_run_case(
                        model,
                        long_prompt,
                        short_prompt,
                        policy,
                        budget,
                        chunk_size,
                        max_new_tokens,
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
    """Parse arguments and run the real CUDA benchmark."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="hf-internal-testing/tiny-random-GPTNeoXForCausalLM")
    parser.add_argument("--output", type=Path, default=Path("results/chunked_prefill_real.csv"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("float16", "float32"), default="float16")
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repetitions", type=int, default=3)
    args = parser.parse_args()
    dtype = torch.float16 if args.dtype == "float16" else torch.float32
    print(
        run(
            args.model,
            args.output,
            device=args.device,
            dtype=dtype,
            warmups=args.warmups,
            repetitions=args.repetitions,
        )
    )


if __name__ == "__main__":
    main()

"""Measure real-model cold versus warm prefix-cache TTFT."""

import argparse
import csv
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from nanoserve.cache import KVCacheConfig, PagedKVCache
from nanoserve.engine import HuggingFaceBackend, PrefillDecodeScheduler
from nanoserve.model import Model


def _load_model(model_name: str, device: str) -> Tuple[Model, AutoTokenizer]:
    """Load one real causal model and tokenizer for both comparison arms."""

    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=dtype, trust_remote_code=False
    ).to(device)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return Model(model, tokenizer, model.config, device), tokenizer


def _cache_for(model: Model, device: str) -> PagedKVCache:
    """Create a cache sized for the loaded model and one comparison request."""

    config = model.config
    return PagedKVCache(
        KVCacheConfig(
            num_blocks=64,
            block_size=4,
            num_layers=config.num_hidden_layers,
            num_kv_heads=getattr(config, "num_key_value_heads", config.num_attention_heads),
            head_dim=config.hidden_size // config.num_attention_heads,
            dtype=torch.float16 if device.startswith("cuda") else torch.float32,
            device=device,
        )
    )


def _run_request(
    model: Model,
    cache: PagedKVCache,
    prompt: Tuple[int, ...],
    request_id: str,
    use_direct_attention: bool,
    use_direct_llama: bool,
    use_direct_triton: bool,
) -> Tuple[float, int]:
    """Run one request and return TTFT and prompt tokens sent to prefill."""

    scheduler = PrefillDecodeScheduler(cache, max_batch_size=1, prefill_budget_tokens=512)
    scheduler.submit(prompt, 1, request_id=request_id)
    backend = HuggingFaceBackend(
        model,
        cache,
        use_direct_attention=use_direct_attention,
        use_direct_llama=use_direct_llama,
        use_direct_triton=use_direct_triton,
    )
    if cache.config.device != "cpu":
        torch.cuda.synchronize(cache.config.device)
    started = time.perf_counter()
    prefilled_tokens = 0
    while scheduler.waiting_count or scheduler.running_count:
        result = scheduler.step(backend)
        prefilled_tokens += result.prefilled_tokens
    if cache.config.device != "cpu":
        torch.cuda.synchronize(cache.config.device)
    return (time.perf_counter() - started) * 1000, prefilled_tokens


def run_real_prefix_benchmark(
    model_name: str,
    device: str,
    prompt_token_count: int = 32,
    repetitions: int = 3,
    use_direct_attention: bool = True,
    use_direct_llama: bool = False,
    use_direct_triton: bool = False,
) -> List[Dict[str, float]]:
    """Run cold and warm requests against one real Hugging Face model."""

    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if repetitions <= 0:
        raise ValueError("repetitions must be positive")
    model, tokenizer = _load_model(model_name, device)
    if prompt_token_count < 16:
        raise ValueError("prompt_token_count must be at least 16")
    tokens = tokenizer.encode("Explain how a compiler turns source code into machine code. " * 64)
    prompt = tuple(tokens[:prompt_token_count])
    if len(prompt) < prompt_token_count:
        prompt = prompt + (tokenizer.eos_token_id,) * (prompt_token_count - len(prompt))
    prefix_length = max(4, len(prompt) - 8)
    prefix_length -= prefix_length % 4

    # Warm CUDA kernels and allocator paths before collecting either arm.
    _run_request(
        model,
        _cache_for(model, device),
        prompt,
        "warmup",
        use_direct_attention,
        use_direct_llama,
        use_direct_triton,
    )
    rows = []
    for trial in range(1, repetitions + 1):
        cold_cache = _cache_for(model, device)
        cold_ttft, cold_prefill = _run_request(
            model,
            cold_cache,
            prompt,
            f"cold-{trial}",
            use_direct_attention,
            use_direct_llama,
            use_direct_triton,
        )
        warm_cache = _cache_for(model, device)
        _run_request(
            model,
            warm_cache,
            prompt[:prefix_length],
            f"seed-{trial}",
            use_direct_attention,
            use_direct_llama,
            use_direct_triton,
        )
        warm_ttft, warm_prefill = _run_request(
            model,
            warm_cache,
            prompt,
            f"warm-{trial}",
            use_direct_attention,
            use_direct_llama,
            use_direct_triton,
        )
        rows.append(
            {
                "trial": float(trial),
                "model": model_name,
                "device": device,
                "prompt_tokens": float(len(prompt)),
                "cached_prefix_tokens": float(prefix_length),
                "cold_prefill_tokens": float(cold_prefill),
                "warm_prefill_tokens": float(warm_prefill),
                "cold_ttft_ms": cold_ttft,
                "warm_ttft_ms": warm_ttft,
                "ttft_reduction": (cold_ttft - warm_ttft) / cold_ttft,
            }
        )
    return rows


def main() -> None:
    """Run and persist the real-model prefix-cache comparison."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--prompt-tokens", type=int, default=32)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--backend", choices=("direct", "generic"), default="direct")
    parser.add_argument("--direct-triton", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    rows = run_real_prefix_benchmark(
        args.model,
        args.device,
        args.prompt_tokens,
        args.repetitions,
        use_direct_attention=args.backend == "direct",
        use_direct_llama=args.backend == "direct",
        use_direct_triton=args.direct_triton,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "prefix_cache_real.csv"
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(
            f"trial={int(row['trial'])} model={row['model']} device={row['device']} "
            f"cold_ttft={row['cold_ttft_ms']:.2f}ms "
            f"warm_ttft={row['warm_ttft_ms']:.2f}ms "
            f"reduction={row['ttft_reduction']:.1%}"
        )


if __name__ == "__main__":
    main()

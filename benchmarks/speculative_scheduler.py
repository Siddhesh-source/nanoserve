"""Real-model scheduler benchmark for normal versus speculative decoding."""

import argparse
import csv
import time
from pathlib import Path
from typing import Dict, List

import torch

from nanoserve.cache import KVCacheConfig, PagedKVCache
from nanoserve.engine import HuggingFaceBackend, PrefillDecodeScheduler
from nanoserve.model import Model, load_model


def _make_cache(model: Model, num_blocks: int, device: str, dtype: torch.dtype) -> PagedKVCache:
    """Create a cache compatible with a loaded causal model."""

    config = model.config
    num_kv_heads = getattr(config, "num_key_value_heads", config.num_attention_heads)
    head_dim = config.hidden_size // config.num_attention_heads
    return PagedKVCache(
        KVCacheConfig(
            num_blocks,
            16,
            config.num_hidden_layers,
            num_kv_heads,
            head_dim,
            device=torch.device(device),
            dtype=dtype,
        )
    )


def _run_case(
    model: Model,
    draft_model: Model | None,
    prompt_tokens: tuple[int, ...],
    concurrency: int,
    max_new_tokens: int,
    speculative_tokens: int,
    direct_speculative_kv: bool = True,
) -> Dict[str, float | int | str]:
    """Run one concurrency point through the complete scheduler path."""

    cache = _make_cache(
        model, max(256, concurrency * 16), model.device, next(model.model.parameters()).dtype
    )
    scheduler = PrefillDecodeScheduler(
        cache,
        max_batch_size=concurrency,
        prefill_budget_tokens=max(512, len(prompt_tokens) * concurrency),
        speculative_tokens=speculative_tokens,
    )
    for index in range(concurrency):
        scheduler.submit(prompt_tokens, max_new_tokens, request_id=f"request-{index}")
    backend = HuggingFaceBackend(
        model,
        cache,
        draft_model=draft_model,
        direct_speculative_kv=direct_speculative_kv,
    )
    if model.device.startswith("cuda"):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    while scheduler.waiting_count or scheduler.running_count:
        scheduler.step(backend)
    if model.device.startswith("cuda"):
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    metrics = scheduler.metrics()
    return {
        "concurrency": concurrency,
        "speculative_tokens": speculative_tokens,
        "elapsed_ms": elapsed * 1000,
        "throughput_tokens_per_second": metrics["generated_tokens"] / elapsed,
        "median_ttft_ms": metrics["median_ttft_ms"],
        "p95_ttft_ms": metrics["p95_ttft_ms"],
        "p95_inter_token_ms": metrics["p95_inter_token_ms"],
        "batch_utilization": metrics["batch_utilization"],
        "acceptance_rate": metrics["speculative_acceptance_rate"],
        "proposed_tokens": metrics["speculative_proposed_tokens"],
        "accepted_tokens": metrics["speculative_accepted_tokens"],
        "fallback_tokens": metrics["speculative_fallback_tokens"],
        "gpu_memory_mb": (
            torch.cuda.max_memory_allocated() / 1024**2 if model.device.startswith("cuda") else 0.0
        ),
    }


def run(
    target_model_name: str,
    draft_model_name: str | None,
    prompt: str,
    max_new_tokens: int,
    device: str,
    dtype: torch.dtype,
    output: Path,
    warmups: int = 1,
    repetitions: int = 3,
) -> Path:
    """Run repeated normal and speculative cases at the required concurrency points."""

    if warmups < 0:
        raise ValueError("warmups must be non-negative")
    if repetitions <= 0:
        raise ValueError("repetitions must be positive")
    torch.manual_seed(0)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)

    model = load_model(target_model_name, device=device, dtype=dtype)
    draft_model = (
        load_model(draft_model_name, device=device, dtype=dtype) if draft_model_name else None
    )
    if draft_model is not None and model.tokenizer.get_vocab() != draft_model.tokenizer.get_vocab():
        raise ValueError("target and draft tokenizers must have identical vocabularies")
    prompt_tokens = tuple(model.encode(prompt)[0].tolist())
    rows: List[Dict[str, float | int | str]] = []
    for concurrency in (1, 4, 16, 32):
        cases = [("normal", None, 0, True)]
        if draft_model is not None:
            cases.extend(
                [
                    ("speculative_legacy", draft_model, 4, False),
                    ("speculative_direct", draft_model, 4, True),
                ]
            )
        for mode, case_draft, speculative_tokens, direct_speculative_kv in cases:
            for _ in range(warmups):
                _run_case(
                    model,
                    case_draft,
                    prompt_tokens,
                    concurrency,
                    max_new_tokens,
                    speculative_tokens,
                    direct_speculative_kv,
                )
            for repetition in range(repetitions):
                rows.append(
                    {
                        "mode": mode,
                        "repetition": repetition + 1,
                        **_run_case(
                            model,
                            case_draft,
                            prompt_tokens,
                            concurrency,
                            max_new_tokens,
                            speculative_tokens,
                            direct_speculative_kv,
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
    """Parse arguments and write the reproducible scheduler benchmark."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--target-model", required=True)
    parser.add_argument("--draft-model")
    parser.add_argument("--prompt", default="Explain how a compiler works.")
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("float32", "float16"), default="float16")
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path("results/speculative_scheduler.csv"))
    args = parser.parse_args()
    dtype = torch.float16 if args.dtype == "float16" else torch.float32
    print(
        run(
            args.target_model,
            args.draft_model,
            args.prompt,
            args.max_new_tokens,
            args.device,
            dtype,
            args.output,
            args.warmups,
            args.repetitions,
        )
    )


if __name__ == "__main__":
    main()

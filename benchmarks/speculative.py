"""Real-model greedy speculative decoding benchmark.

This benchmark requires target and draft models with the same tokenizer and
vocabulary. It reports exactness, acceptance, forward counts, and latency; it
does not infer a speedup when the draft and target are the same model.
"""

import argparse
import statistics
import time

import torch

from nanoserve.model import load_model
from nanoserve.sampling import Sampler
from typing import Optional

from nanoserve.speculative import SpeculativeStats, _speculative_generate_uncached


def run(
    target_name: str,
    draft_name: str,
    prompt: str,
    max_new_tokens: int,
    draft_tokens: int,
    device: str,
    dtype: torch.dtype,
    repetitions: int = 3,
    warmups: int = 1,
    sampler: Optional[Sampler] = None,
) -> dict[str, object]:
    """Run target-only, uncached, and KV-cached generation on one prompt."""

    if repetitions <= 0 or warmups < 0:
        raise ValueError("repetitions must be positive and warmups cannot be negative")

    target = load_model(target_name, device=device, dtype=dtype)
    draft = load_model(draft_name, device=device, dtype=dtype)
    if target.tokenizer.get_vocab() != draft.tokenizer.get_vocab():
        raise ValueError("target and draft tokenizers must have identical vocabularies")
    input_ids = target.encode(prompt)

    def synchronize() -> None:
        if input_ids.device.type == "cuda":
            torch.cuda.synchronize(input_ids.device)

    def measure(
        mode: str,
    ) -> tuple[float, torch.Tensor, Optional[SpeculativeStats]]:
        """Warm and time one decoding mode, returning median latency."""

        timings: list[float] = []
        outputs: list[torch.Tensor] = []
        stats: Optional[SpeculativeStats] = None
        for _ in range(warmups + repetitions):
            synchronize()
            start = time.perf_counter()
            if mode == "baseline":
                output = target.generate(input_ids, max_new_tokens=max_new_tokens, sampler=sampler)
            elif mode == "uncached":
                output, stats = _speculative_generate_uncached(
                    target, draft, input_ids, max_new_tokens, draft_tokens, sampler=sampler
                )
            else:
                output, stats = target.generate_speculative(
                    draft,
                    input_ids,
                    max_new_tokens=max_new_tokens,
                    draft_tokens=draft_tokens,
                    sampler=sampler,
                )
            synchronize()
            if _ >= warmups:
                timings.append((time.perf_counter() - start) * 1000)
            outputs.append(output)
        return statistics.median(timings), outputs[-1], stats

    baseline_ms, baseline, _ = measure("baseline")
    uncached_ms, uncached, _ = measure("uncached")
    cached_ms, cached, stats = measure("cached")
    if sampler is None or sampler.strategy == "greedy":
        if not torch.equal(baseline, uncached) or not torch.equal(baseline, cached):
            raise AssertionError("speculative output diverged from target-only greedy output")
    elif baseline.shape != uncached.shape or baseline.shape != cached.shape:
        raise AssertionError("speculative sampling changed the requested output length")
    if stats is None:
        raise AssertionError("cached benchmark did not return speculative metrics")

    return {
        "target_model": target_name,
        "draft_model": draft_name,
        "device": device,
        "dtype": str(dtype),
        "prompt_tokens": int(input_ids.shape[1]),
        "new_tokens": max_new_tokens,
        "draft_tokens": draft_tokens,
        "sampling_strategy": sampler.strategy if sampler is not None else "greedy",
        "baseline_ms": baseline_ms,
        "uncached_ms": uncached_ms,
        "cached_ms": cached_ms,
        "uncached_speedup": baseline_ms / uncached_ms if uncached_ms else 0.0,
        "cached_speedup": baseline_ms / cached_ms if cached_ms else 0.0,
        "cache_optimization": uncached_ms / cached_ms if cached_ms else 0.0,
        "acceptance_rate": stats.acceptance_rate,
        "target_forwards": stats.target_forwards,
        "draft_forwards": stats.draft_forwards,
        "fallback_tokens": stats.fallback_tokens,
        "exact_token_match_checked": sampler is None or sampler.strategy == "greedy",
    }


def main() -> None:
    """Parse benchmark arguments and print one machine-readable result."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--target-model", required=True)
    parser.add_argument("--draft-model", required=True)
    parser.add_argument("--prompt", default="Explain how a compiler works.")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--draft-tokens", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("float32", "float16"), default="float16")
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument(
        "--strategy", choices=("greedy", "temperature", "top_k", "top_p"), default="greedy"
    )
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--top-p", type=float)
    args = parser.parse_args()
    dtype = torch.float16 if args.dtype == "float16" else torch.float32
    sampler = Sampler(
        strategy=args.strategy,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
    )
    result = run(
        args.target_model,
        args.draft_model,
        args.prompt,
        args.max_new_tokens,
        args.draft_tokens,
        args.device,
        dtype,
        repetitions=args.repetitions,
        warmups=args.warmups,
        sampler=sampler,
    )
    for key, value in result.items():
        print(f"{key}={value}")


if __name__ == "__main__":
    main()

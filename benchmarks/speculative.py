"""Real-model greedy speculative decoding benchmark.

This benchmark requires target and draft models with the same tokenizer and
vocabulary. It reports exactness, acceptance, forward counts, and latency; it
does not infer a speedup when the draft and target are the same model.
"""

import argparse
import time

import torch

from nanoserve.model import load_model


def run(
    target_name: str,
    draft_name: str,
    prompt: str,
    max_new_tokens: int,
    draft_tokens: int,
    device: str,
    dtype: torch.dtype,
) -> dict[str, object]:
    """Run target-only and speculative greedy generation on one prompt."""

    target = load_model(target_name, device=device, dtype=dtype)
    draft = load_model(draft_name, device=device, dtype=dtype)
    if target.tokenizer.get_vocab() != draft.tokenizer.get_vocab():
        raise ValueError("target and draft tokenizers must have identical vocabularies")
    input_ids = target.encode(prompt)

    def synchronize() -> None:
        if input_ids.device.type == "cuda":
            torch.cuda.synchronize(input_ids.device)

    synchronize()
    start = time.perf_counter()
    baseline = target.generate(input_ids, max_new_tokens=max_new_tokens)
    synchronize()
    baseline_ms = (time.perf_counter() - start) * 1000

    synchronize()
    start = time.perf_counter()
    speculative, stats = target.generate_speculative(
        draft, input_ids, max_new_tokens=max_new_tokens, draft_tokens=draft_tokens
    )
    synchronize()
    speculative_ms = (time.perf_counter() - start) * 1000
    if not torch.equal(baseline, speculative):
        raise AssertionError("speculative output diverged from target-only greedy output")

    return {
        "target_model": target_name,
        "draft_model": draft_name,
        "device": device,
        "dtype": str(dtype),
        "prompt_tokens": int(input_ids.shape[1]),
        "new_tokens": max_new_tokens,
        "draft_tokens": draft_tokens,
        "baseline_ms": baseline_ms,
        "speculative_ms": speculative_ms,
        "speedup": baseline_ms / speculative_ms if speculative_ms else 0.0,
        "acceptance_rate": stats.acceptance_rate,
        "target_forwards": stats.target_forwards,
        "draft_forwards": stats.draft_forwards,
        "fallback_tokens": stats.fallback_tokens,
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
    args = parser.parse_args()
    dtype = torch.float16 if args.dtype == "float16" else torch.float32
    result = run(
        args.target_model,
        args.draft_model,
        args.prompt,
        args.max_new_tokens,
        args.draft_tokens,
        args.device,
        dtype,
    )
    for key, value in result.items():
        print(f"{key}={value}")


if __name__ == "__main__":
    main()

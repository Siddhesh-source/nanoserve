# Critic Gate: Weight-only int8 quantization

## Scope and baseline

- Feature: Issue #51, portable per-output-channel int8 weight-only quantization.
- Baseline commit: `0e7e43d` (SLO-aware dynamic prefill on `master`).
- Changed behavior: opt-in transformation in `nanoserve/quantization.py`; the
  default model-loading and inference paths are unchanged.
- Evidence: Python 3.11 full suite and TinyLlama RTX 3050 benchmark.

## Reviewed paths

The review traced layer construction, recursive module replacement, output
head exclusion, forward dequantization, bias handling, device movement through
registered buffers, state-dict serialization, repeated quantization, and
benchmark accounting. This phase has no scheduler, request lifecycle, cache
ownership, or API mutation path.

## Findings and remediation

### High — reference forward is slower than floating point

The quantized layer materializes a floating-point weight for every forward.
The RTX 3050 run measured 71.3 ms floating point versus 107.9 ms quantized.
This is a performance drawback, not a correctness blocker. It is explicitly
documented, kept opt-in, and passed to the optimization-betterment gate.

### Medium — output-head quantization could amplify logit error

The first implementation did not preserve the output head by default. The
contract was corrected before completion: `lm_head` and `embed_out` are default
exclusions, and a regression test verifies that behavior.

### Medium — reference representation is not an accelerator backend

The implementation does not claim native int8 GEMM. It provides a portable
storage and correctness baseline; fused accelerator execution is a separate
phase with a separate acceptance gate.

### Low — calibration evidence is narrow

The four-sentence perplexity proxy is deliberately reproducible but cannot
predict broad task quality. The benchmark page labels this limitation and
does not generalize the number.

## Tests and checks

- Quantization tests: 9 passed.
- Full Python 3.11 suite: 191 passed, 5 skipped.
- Black and flake8: passed for changed Python files.
- RTX 3050 TinyLlama run: completed with synchronized timing.

## Decision

**PASS WITH OPEN FOLLOW-UP.** No correctness, lifecycle, capacity-safety, or
reproducibility blocker remains in the portable feature. The latency drawback
is intentionally unresolved in this phase and is tracked by the optimization
gate as the next fused-backend experiment.

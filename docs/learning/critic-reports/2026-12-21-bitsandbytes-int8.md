# Critic Gate: Optional bitsandbytes int8 backend

## Scope and baseline

- Feature: Issue #55, optional bitsandbytes functional execution backend.
- Baseline: merged native int8 GEMM experiment from `7a8786d`.
- Changed behavior: `QuantizationConfig(backend="bitsandbytes")`; default and
  existing backends are unchanged.

## Reviewed paths

The review covered optional import behavior, CUDA/device checks, vectorwise
activation quantization, weight-stat conversion, int8 matmul/dequantization,
bias handling, output reshaping, fallback on import/runtime failure, model
traversal, benchmark accounting, and dependency isolation.

## Findings and remediation

### High — backend does not improve latency locally

At 128 tokens on the RTX 3050, bitsandbytes measured 151.3 ms versus 65.1 ms
fp16 and 93.5 ms portable int8. This is recorded as a no-go and the backend is
not default or presented as a speedup.

### Medium — optional dependency must not affect imports

bitsandbytes is imported only inside the backend execution method. NanoServe's
normal import and reference path remain usable without the package. The
dependency is exposed through the optional `quantization` extra.

### Medium — calibration result is not broad quality evidence

The bitsandbytes run produced 46.3053 on the four-sentence calibration set.
That lower value is not treated as a quality claim; layer parity tolerance,
not a tiny perplexity sample, is the correctness gate.

### Low — compatibility is hardware-dependent

Missing package, missing CUDA, and runtime errors fall back to the reference
path. The project makes no universal hardware claim.

## Tests and checks

- Python 3.10 CUDA quantization tests: 13 passed.
- Black and flake8: passed for changed Python files.
- TinyLlama RTX 3050 three-way/four-way benchmark: completed.

## Decision

**PASS WITH OPEN FOLLOW-UP.** Optional execution and fallback behavior are
covered. Latency promotion is blocked by real-model evidence and is handed to
the optimization gate.

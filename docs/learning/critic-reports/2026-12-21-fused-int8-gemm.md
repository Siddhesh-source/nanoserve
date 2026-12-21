# Critic Gate: Fused CUDA int8 GEMM

## Scope and baseline

- Feature: Issue #53, opt-in CUDA int8 GEMM for quantized linear layers.
- Baseline: merged portable quantization from `240bb31`.
- Changed behavior: `QuantizationConfig(backend="int8_gemm")` and runtime
  backend switching; default reference quantization is unchanged.

## Reviewed paths

The review covered quantized-layer construction, padded matrix dimensions,
per-token activation scales, integer accumulation, output rescaling and bias,
small-matrix fallback, CPU fallback, state buffers, model traversal, and
benchmark reporting. No scheduler, cache ownership, request lifecycle, or API
state is changed.

## Findings and remediation

### High — fused execution is slower than fp16

The RTX 3050 result at 128 prefill tokens was 154.8 ms fused versus 67.7 ms
fp16 and 95.2 ms portable int8. This is a performance no-go, not a hidden
success. The backend remains opt-in and the benchmark page records the exact
workload and limitation.

### Medium — small GEMM shapes amplify launch overhead

Decode-shaped matrices are too small for the int8 primitive to be useful. A
32-row guard routes those calls to the portable reference path. The 8-token
control run confirms fused 105.3 ms versus reference 112.3 ms, while fp16 is
78.5 ms.

### Medium — quantized activations change model numerics

The fused path uses per-token activation scales. The 128-token perplexity
matched the portable path at 51.5024 in the recorded run, and a CUDA output
parity test uses a declared tolerance. This is not an exact-logit path and is
not presented as one.

### Low — primitive support is hardware-specific

The implementation catches unsupported CUDA shape/runtime errors and falls
back to the reference path. It does not claim universal CUDA support.

## Tests and checks

- Quantization tests: 12 passed on Python 3.10 with CUDA; 10 passed on Python
  3.11 with CUDA skipped where unavailable.
- Black and flake8: passed for changed Python files.
- TinyLlama RTX 3050 short and 128-token benchmarks: completed.

## Decision

**PASS WITH OPEN FOLLOW-UP.** Correctness, fallback safety, and reproducibility
are covered. Latency promotion is blocked by measured regression and is
handed to the optimization gate; the default path is protected.

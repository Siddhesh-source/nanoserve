# Critic report: fused-attention promotion gate

## Scope

Reviewed the Phase 25 change adding fail-fast validation for the optional
Triton direct backend and `scripts/check_acceleration_env.py`. The default
Hugging Face and direct SDPA paths are unchanged.

## Findings

- The environment probe reports PyTorch, CUDA, GPU identity, Triton presence,
  and a single `supported_fused_gate` decision.
- `use_direct_triton=True` now fails before model execution with an actionable
  optional-dependency message.
- The probe does not install packages or mutate the environment.
- The Triton kernel remains opt-in; no unsupported fallback is silently
  represented as fused execution.
- No cache ownership, admission, cancellation, or tenant-isolation behavior
  changed.

## Verification

- Full suite: 259 passed, 7 skipped.
- Coverage: 90.62%.
- Black and flake8: passed.
- Learning-gate verifier: passed.
- Environment probe: CUDA available on RTX 3050; Triton unavailable;
  `supported_fused_gate=false`.

## Decision

**PASS WITH OPEN FOLLOW-UP.** The gate is correct and reproducible. The fused
kernel remains externally blocked by the missing Triton dependency and is not
promoted.

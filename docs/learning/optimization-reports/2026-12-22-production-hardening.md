# Optimization-Betterment Gate: Production Failure-Path Hardening

## Target

Improve production failure handling without changing successful API semantics:
failed requests must terminate, release request-owned state, and leave no
unobserved cleanup path. The quality target is greater than 90% coverage for
core modules, measured by the local full suite.

## Baseline and root cause

The baseline suite passed 202 tests at 78% total coverage. Inspection found that
`InferenceService.collect` raised immediately when it received an error event,
so it skipped `close_request`. A terminal request could remain in
`InferenceService._requests` after a backend failure. This is an operability and
lifecycle correctness issue, not a performance issue.

## Strategy selected

Use structured failure injection at the component boundaries and enforce cleanup
with `try/finally` around the non-streaming event consumer. This follows the
existing scheduler cleanup design and keeps the success path unchanged.

Rejected for this phase:

1. Global request-map sweeping: it would hide ownership bugs and add unrelated
   timing behavior.
2. Background cleanup timers: they would make failure behavior nondeterministic
   and complicate client-visible error handling.
3. GPU-only validation: it would not test the discovered API lifecycle defect and
   would waste the queued remote benchmark allocation.

## Implementation

- `nanoserve/api.py`: `InferenceService.collect` now always calls
  `close_request` in `finally`.
- `tests/test_api.py`: validation envelope, stopped-service, worker-error,
  cancellation, admission, and tokenizer failure tests.
- `tests/test_engine.py`: missing-context speculative and cache-write failure tests.
- `tests/test_quantization.py`: CPU fallback, serialized-state, and backend validation tests.
- `tests/test_speculative.py`: empty-prompt, zero-token, cached rollback, and
  cached sampling strategy tests.
- `nanoserve/engine/backend.py`: corrected the Llama capability check and added
  a direct paged-decode integration test that verifies attention dispatch and
  KV materialization.

## Before and after

| Measure | Baseline | After | Interpretation |
|---|---:|---:|---|
| Full tests passed | 202 | 223 | Twenty-one new regression checks pass |
| Skipped tests | 8 | 8 | CUDA-dependent skips unchanged |
| Total line coverage | 78% | 90.15% | Enforced 90% minimum passes |
| Black and flake8 | pass | pass | Changed files pass Black at 100 columns and flake8 |
| API focused tests | existing | 10 passed | Error cleanup is directly exercised |
| GPU benchmark | pending | pending | Kaggle queue is an external blocker |

## Promotion decision

**Promote the cleanup fix, direct Llama correction, and regression tests.**
The request leak and decoder capability defect are fixed with deterministic
evidence, and the 90% line-coverage gate passes locally.

## Remaining blocker and next experiment

The remaining work is environment-specific accelerator validation, not a local
coverage blocker. The optional Triton and CUDA quantization paths need their
Linux/RTX 3050 tests when that environment is available. The Kaggle vLLM run
has a separate external queue blocker and must not be mixed with this result.

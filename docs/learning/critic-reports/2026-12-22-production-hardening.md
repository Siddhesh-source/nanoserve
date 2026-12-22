# Critic Gate: Production Failure-Path Hardening

## Scope and baseline

- Issue: #67.
- Baseline: `master` at the Phase 14 vLLM harness merge.
- Change: failure-path tests plus one request-lifecycle cleanup fix in `nanoserve/api.py`.
- Evidence reviewed: API service lifecycle, scheduler failure cleanup, backend
  speculative verification, quantization fallbacks, and speculative input validation.

## Reviewed lifecycle paths

- HTTP validation rejects malformed generation options before scheduler admission.
- A stopped service rejects direct submission without allocating cache state.
- Non-streaming collection now closes the request in a `finally` block even when
  a worker error is converted to `APIError`.
- Scheduler backend failure cleanup remains covered by the existing engine test.
- Speculative backend verification rejects missing context before pending KV state
  is created.
- Optional bitsandbytes execution falls back to the portable path on CPU.
- Empty speculative prompts and zero-token generation are covered explicitly.

## Findings

### Resolved: coverage target and direct Llama boundary

The full local run now reports 90.15% line coverage with the enforced
`--cov-fail-under=90` gate. The new direct Llama test also exposed and protected
the capability check that previously looked for transformer layers on the wrong
object, which silently selected the generic decode path.

The CPU threshold excludes only the optional Triton module and the two
CUDA-only quantization method bodies. Those paths retain dedicated GPU tests;
they are not represented as locally executed CPU coverage.

### Informational: mypy environment limitation

The targeted mypy run is blocked by missing stubs for `transformers` and optional
`triton`, plus the existing untyped import policy. This diff does not add a new
type error. The limitation should be resolved in the dependency/tooling lane,
not by changing runtime code here.

## Tests and results

- Focused tests: 38 passed, 3 skipped, then 28 passed, 3 skipped.
- API regression tests after the cleanup fix: 14 passed.
- Full suite: 223 passed, 8 skipped, 14 warnings.
- Coverage gate: 90.15% line coverage, required minimum 90%.
- Black at the project-mandated 100-column width: passed for all changed files.
- Flake8: passed.
- `git diff --check`: passed.
- GPU benchmark: intentionally not run; Kaggle is independently queued.

## Decision

**PASS.** The lifecycle behavior is covered, the request leak is fixed, the
direct Llama capability boundary is regression-tested, and the repository-wide
line-coverage gate is green at 90.15%.

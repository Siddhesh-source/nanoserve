# Critic Gate: Adaptive Chunked Prefill

## Scope and baseline

- Feature: Issue #41, adaptive chunked prefill.
- Baseline: merged fair chunked prefill at `ae4b4e6`.
- Implementation: merge commit `7cf04d2`.
- Reviewed paths: scheduler prefill allocation, request phase transitions,
  cache writes, backend prefill batching, cancellation, benchmarks, tests, and
  benchmark documentation.

## Findings

### Correctness — no blocker found

`adaptive` is explicitly validated at construction. It allocates only within
`prefill_budget_tokens`, writes matching cache tokens, preserves the existing
prefill/decode lifecycle, and completes a short request without mixing it with
a long request in the first backend prefill batch. Existing cancellation and
failure-cleanup tests remain green.

### Lifecycle and capacity — no blocker found

The policy uses the same admission and paged-cache ownership paths as
`insertion` and `fair`. It does not bypass cache capacity checks or change
release behavior. The adaptive regression leaves the long request in PREFILL
and allows it to continue on later steps.

### Performance — optimization follow-up required

The real RTX 3050 evidence shows adaptive improves short TTFT versus fair, but
does not beat insertion on overall throughput or p95 TTFT. This is a material
policy trade-off, not a correctness failure, and is therefore passed to the
optimization-betterment gate. Adaptive remains opt-in.

### Test/documentation — no blocker found

The scheduler regression, synthetic policy benchmark, synchronized CUDA smoke,
benchmark page, benchmark index, and local blocker ledger were updated. The
benchmark correctly labels the tiny GPT-NeoX run as integration evidence rather
than a production throughput claim.

## Verification

- Black: pass.
- flake8: pass.
- Python 3.11: 178 passed, 5 skipped.
- Python 3.10 CUDA environment: 178 passed, 5 skipped.
- CI: style, Python 3.10, and Python 3.11 passed on PR #42.
- mypy: existing environment limitation; missing Triton stubs and untyped
  Transformers packages. No new type error was introduced by this feature.

## Decision

**PASS WITH OPEN FOLLOW-UP.** The implementation is correct and operationally
safe. The optimization target remains open because insertion still leads on
overall throughput and p95 TTFT. The optimization-betterment gate must test a
workload-aware adaptive threshold on the same model and hardware before policy
promotion is considered.

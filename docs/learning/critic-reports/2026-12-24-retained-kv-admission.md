# Critic report: fixed-budget retained model-KV admission

## Scope and baseline

- Issue: #73
- Baseline: `master` at `a58fa11`
- Changed paths: `nanoserve/engine/types.py`, `nanoserve/engine/backend.py`,
  `nanoserve/engine/scheduler.py`, `benchmarks/retained_kv_admission.py`,
  `tests/test_engine.py`, and benchmark documentation.
- Goal: prevent opt-in retained model KV reservations from exceeding a fixed
  budget while preserving existing behavior when the option is unset.

## Lifecycle review

The scheduler computes a worst-case reservation before allocating paged KV
blocks. A request enters the reservation ledger only after cache allocation
succeeds. Completion, cancellation, and backend failure all pass through
`_release_backend_state`, which removes the reservation before releasing
backend state. Waiting requests remain in order when either batch slots, paged
KV blocks, or the retained-past budget is unavailable.

The backend estimate uses the model parameter dtype and authoritative cache
dimensions. The estimate covers prompt tokens plus `max_new_tokens`, so it is
conservative for early EOS. Backends that do not retain model past bypass the
optional budget. A retaining backend without an estimator fails closed instead
of admitting work without a bound.

## Findings

### Blockers

None found. Unit and lifecycle tests cover budget admission, FIFO waiting,
cancellation, backend failure, unsupported estimator behavior, and existing
capacity behavior.

### High and medium findings

None found in the portable implementation.

### Low and informational findings

- The reservation is conservative and may underutilize memory when requests
  finish before their maximum output length.
- The environment has no CUDA device, so RTX 3050 performance evidence remains
  unverified. This is an environment limitation, not a correctness failure.
- The budget ledger currently sums reservations during admission and metrics;
  this is acceptable for the bounded scheduler queue and should be profiled
  before introducing a counter or more complex accounting.

## Verification

- Black, line length 100: pass.
- flake8: pass.
- Focused engine tests: 37 passed.
- Full suite: 237 passed, 8 skipped.
- Coverage: 90.15%, above the 90% project threshold.
- CPU TinyLlama smoke: fixed budget admitted one request at a time at
  concurrency 4, kept three requests waiting, completed all four, and passed
  cache/model cleanup.

## Decision

**PASS WITH OPEN FOLLOW-UP.** The admission safety implementation is correct
and lifecycle-complete. GPU pressure and performance evidence must be run on
the RTX 3050 before making a GPU performance claim.

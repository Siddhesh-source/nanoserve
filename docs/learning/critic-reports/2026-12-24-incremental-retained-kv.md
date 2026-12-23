# Critic report: incremental retained model-KV reservations

## Scope and baseline

- Issue: #75
- Baseline: merged Phase 15 at `b402e80`
- Goal: reduce conservative retained-KV reservation without allowing budget
  overcommit or request deadlock.
- Changed areas: scheduler admission/decode selection, backend live-mirror
  eviction, backend protocol, benchmark, tests, and benchmark documentation.

## Lifecycle review

Incremental admission first checks that the request's full maximum length can
fit within the configured budget. It then reserves prompt KV plus one decode
step. Before each regular decode, the scheduler grows reservations for the
selected batch. If no candidate can grow, it evicts non-selected live mirrors
while leaving authoritative paged KV untouched, then schedules one request.
The evicted request reconstructs model past from paged KV when selected again.

Completion, cancellation, and backend failure still release both the paged
sequence and reservation ledger. Speculative decoding remains on worst-case
reservations, avoiding an unsafe mismatch between multi-token commits and
single-token incremental accounting.

## Findings

### Blockers

None found. The first one-token-only design was rejected during review because
it could deadlock when all active requests needed another token but the budget
had no slack. The final implementation adds mirror eviction and a full-request
fit check, and the regression test exercises the previously deadlocking shape.

### High and medium findings

None found in the portable implementation.

### Low and informational findings

- Incremental mode may trade memory savings for paged-KV reconstruction work.
- GPU latency and throughput remain unverified because CUDA is unavailable in
  this environment.
- Eviction order is candidate order, not an age-aware policy. That is adequate
  for the bounded phase but should be profiled before production defaulting.

## Verification

- Black, line length 100: pass.
- flake8: pass.
- Focused engine tests: 40 passed.
- Full suite: 241 passed, 8 skipped.
- Coverage: 90.22%.
- CPU TinyLlama benchmark: worst-case and incremental modes completed every
  request and passed cleanup; incremental peak reservation was 811,008 bytes
  versus 901,120 bytes for worst-case at concurrency 4.

## Decision

**PASS WITH OPEN FOLLOW-UP.** Incremental reservation is safe and opt-in. The
RTX 3050 matrix is still required before making a performance or default-policy
claim.

# Critic Gate: SLO-Adaptive Prefill

## Scope and baseline

- Feature: Issue #49, dynamic SLO-aware prefill scheduling.
- Baseline: insertion, fair, and fixed adaptive policies on master `8df32a9`.
- Reviewed: scheduler policy selection, wait-state accounting, cache writes,
  long-only progress, cancellation/failure lifecycle, metrics, synthetic and
  real-model benchmark harnesses, and documentation.

## Findings

### Blocker found and fixed during local verification

The first implementation treated a low-pressure step as an isolation step even
when no short candidate existed. That produced an empty prefill allocation and
stalled long-only requests. The condition was corrected to require a non-empty
short-candidate set, and a regression test now covers long-only progress.

### Correctness and lifecycle — no remaining blocker

The policy uses the existing paged-cache allocation, prefill batch, decode,
cancellation, and failure-cleanup paths. Budget accounting remains bounded.
Invalid SLO controls are rejected, and the scheduler exposes isolation-step
metrics for diagnosis.

### Performance — measured trade-off

The tuned policy improved throughput and p95 TTFT versus insertion at 4, 16,
and 32 TinyLlama requests. The one-request case slightly favored insertion.
The policy is therefore recommended for mixed concurrency but remains opt-in.

## Verification

- Black: pass.
- flake8: pass.
- Scheduler tests: 25 passed.
- Synthetic 1/4/16/32 matrix completed.
- TinyLlama RTX 3050 1/4/16/32 matrix completed with one warmup and three repetitions.
- GPU memory remained within the 4 GB card budget at approximately 2.21 GiB.

## Decision

**PASS WITH OPEN FOLLOW-UP.** No correctness or lifecycle blocker remains. The
remaining work is production-shaped arrival processes, streaming cancellation,
and longer output SLO validation before changing the global default.

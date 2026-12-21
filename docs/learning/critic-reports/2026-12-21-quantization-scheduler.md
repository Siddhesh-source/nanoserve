# Critic Gate: Scheduler-integrated quantization benchmark

## Scope and baseline

- Feature: Issue #59, real scheduler and paged-KV comparison of quantized
  backends.
- Baseline: merged batch-scaling benchmark from `b967ed1`.
- Changed behavior: benchmark only; no default backend or scheduler behavior
  changed.

## Reviewed paths

The review checked model variant switching, prompt construction, scheduler
submission/admission, prefill batching, decode steps, paged-KV allocation,
prefix-index cleanup, synchronized timing, metrics extraction, and residual
state assertions.

## Findings

### High — prefill proxy gain does not survive serving

At concurrency 16, bitsandbytes reached 8.60 tok/s versus 9.18 for fp16, with
higher p95 TTFT and inter-token latency. The report explicitly rejects a
throughput promotion.

### Medium — prefix entries retain blocks after request completion

The scheduler registers completed prompt prefixes by design. The benchmark
now clears the prefix index after measurement before asserting cleanup, making
the cache ownership boundary explicit rather than treating intentional prefix
reuse as a leak.

### Medium — workload scope is narrow

Only insertion policy, fixed 128-token prompts, four output tokens, and
concurrency 1/4/16 were measured. Arrival processes, cancellation, and
disconnect cleanup remain open follow-ups.

## Evidence

- Scheduler matrix completed on RTX 3050.
- Every row reported `cleanup_ok=1`, zero allocated blocks, and zero logical KV
  tokens after prefix cleanup.
- Existing full suite remains green from the preceding implementation.
- Black, flake8, and learning-gate verification pass.

## Decision

**PASS WITH OPEN FOLLOW-UP.** Lifecycle cleanup and measurement correctness pass.
Bitsandbytes remains an opt-in memory backend, not a default serving backend.

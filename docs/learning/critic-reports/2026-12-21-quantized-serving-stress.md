# Critic report: quantized serving stress

## Scope

Reviewed `benchmarks/quantization_serving_stress.py`, the generated RTX 3050
matrix, documentation, and lifecycle assertions for issue #61.

## Findings

- The benchmark uses the production scheduler, backend, and paged KV cache
  rather than a synthetic token loop.
- Arrival waves and cancellation points are deterministic and auditable.
- The initial wave-index bug was caught by the bounded drain guard and fixed
  before any result was accepted.
- Backend isolation is correct after changing every variant to load a fresh
  model and explicitly quantize int8 variants.
- The benchmark records completed and cancelled requests separately and
  checks both allocated blocks and logical tokens after prefix cleanup.
- Progress output and a diagnostic timeout make stalled replay failures
  actionable.

## Remaining risks

- The committed evidence is one repetition with four generated tokens, not a
  statistical production characterization.
- The deterministic wave pattern produces only 30% batch utilization at
  concurrency 16, so it should not be used as a steady-state capacity claim.
- The final `clear_prefix_cache()` is required because completed prefixes are
  intentionally retained by the cache policy; cleanup evidence therefore
  covers both request retirement and explicit prefix-index teardown.
- The benchmark does not yet model client disconnect timing, retries, or a
  measured arrival distribution.

## Verdict

**PASS WITH FOLLOW-UP.** The implementation is correct for the stated
controlled stress workload and the failure mode discovered during validation is
fixed. Promotion decisions remain backend-specific and must not be generalized
beyond the documented workload.

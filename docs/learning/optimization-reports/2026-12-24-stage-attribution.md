# Optimization gate: synchronized serving-stage attribution

## Trigger

The Phase 19 real T4 comparison reached 74.1%, 45.5%, 35.9%, and 31.9% of
vLLM at concurrency 1, 4, 16, and 32. The target therefore remains open at
high concurrency. The decode-mask microbenchmark did not identify a sufficient
end-to-end gain, so the next optimization must first localize the dominant
stage.

## Strategy

Add a low-risk, opt-in profiler to the real backend. It accumulates synchronized
wall time for prefill, cache reconstruction, decode forward, sampling, and
cache writes. The benchmark records these fields beside the existing throughput,
latency, memory, and cleanup fields. No production default or scheduling policy
changes in this phase.

## Decision

Instrumentation is accepted for the diagnostic gate. Optimization promotion is
deferred until a real CUDA run identifies a dominant stage and a follow-up
change improves the same controlled 1/4/16/32 workload without breaking
correctness or cleanup.

## Verification

The local suite passed with 254 tests, 7 skips, and 90.59% coverage. The Kaggle
runner now uses `--profile-stages` and writes the Phase 20 result stem. The
remaining GPU evidence is explicitly pending and is not represented as a
speedup.

## Next decision rule

Optimize only the largest stage supported by the synchronized trace. Re-run
the same matrix, compare medians, and keep the change opt-in if it improves a
micro-stage but not integrated throughput. If no stage produces a credible
path to the target, record the hardware/runtime blocker rather than altering
the metric definition.

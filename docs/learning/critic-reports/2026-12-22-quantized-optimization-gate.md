# Critic report: quantized optimization gate

## Scope

Reviewed the stage-profile instrumentation, candidate experiments, tests, and
benchmark documentation for the post-issue-61 optimization gate.

## Findings

- Stage timing is opt-in and synchronized, so normal benchmark throughput is
  not perturbed by profiling.
- The wrapper forwards prefill, decode, and release lifecycle calls.
- Cleanup, completed/cancelled counts, and KV state remain asserted.
- The direct decode path was tested as an explicit alternative and remains
  disabled by default.
- The dequantized-weight cache was removed after it failed both performance and
  memory criteria; no rejected candidate remains in production code.
- The benchmark documentation separates diagnostic timings from throughput
  evidence.

## Remaining risks

- Windows CUPTI privileges prevent reliable CUDA operator-level profiling; the
  stage profiler is wall-time attribution, not kernel attribution.
- The optimization evidence is local RTX 3050 evidence and should be repeated
  on a T4 before making a backend-wide decision.
- The controlled arrival pattern intentionally has low utilization at
  concurrency 16.

## Verdict

**PASS WITH NO-GO PROMOTIONS.** The gate is complete and leaves the default
serving path unchanged because neither candidate produced a defensible win.

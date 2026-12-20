# Optimization-Betterment Gate

Run whenever a benchmark, critic review, profiler, or production-like workload
reveals a drawback or misses its target.

1. State the target and exact baseline: model, hardware, dtype, workload,
   concurrency, warmup, repetitions, synchronization, and metrics.
2. Classify the issue as correctness, capacity, latency, throughput, memory,
   observability, security, or operability.
3. Perform root-cause analysis and separate scheduler overhead, model execution,
   cache movement, measurement noise, and workload shape.
4. Consult primary research or mature serving-system designs; record the
   selected strategy and rejected alternatives.
5. Implement the smallest safe improvement with unit, adversarial, lifecycle,
   and failure-cleanup tests.
6. Rerun the identical baseline and improved workload. Report gains,
   regressions, trade-offs, and confidence. Synthetic evidence cannot close a
   real-model blocker.
7. Promote, keep opt-in, or reject the strategy. Update the benchmark page,
   `docs/BENCHMARKS.md`, `docs/agent-context/optimization-ledger.md`, and
   project context.

Write `docs/learning/optimization-reports/<date>-<phase>.md` with baseline,
root cause, strategy, implementation, tests, before/after table, promotion
decision, remaining blocker, and next experiment. Close only when the target
is met, three materially different strategies have been rejected with evidence,
or an external blocker has a reproducible diagnosis, owner, and next experiment.

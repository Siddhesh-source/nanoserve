# Critic Gate

Run after every implementation before calling the work complete.

1. Establish the baseline commit and inspect the complete diff.
2. Trace changed behavior through admission, scheduler state, cache ownership,
   model execution, response/metrics, cancellation, failure, and cleanup as
   applicable.
3. Check correctness, edge cases, capacity, concurrency, performance,
   observability, tenant isolation, documentation, and test quality.
4. Run focused tests and static checks locally. Do not use CI to discover
   ordinary local failures.
5. Classify findings as blocker, high, medium, low, or informational.

Write `docs/learning/critic-reports/<date>-<phase>.md` containing scope,
baseline, reviewed lifecycle paths, findings with evidence and remediation,
tests and results, and an explicit `PASS`, `PASS WITH OPEN FOLLOW-UP`, or
`BLOCKED` decision. Correctness, data-loss, lifecycle-leak, capacity,
security, or reproducibility issues are blockers. Performance drawbacks must
enter the optimization-betterment gate.

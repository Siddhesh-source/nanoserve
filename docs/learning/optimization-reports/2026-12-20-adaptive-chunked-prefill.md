# Optimization-Betterment Gate: Adaptive Chunked Prefill

## Target

Improve short-request time-to-first-token under a mixed long/short workload
without degrading overall throughput and p95 latency enough to make the policy
worse than insertion-order scheduling.

## Controlled baseline

- Hardware: RTX 3050 Laptop GPU, 4 GB, CUDA PyTorch 2.7.1+cu118.
- Model: `hf-internal-testing/tiny-random-GPTNeoXForCausalLM`.
- Dtype: fp16.
- Workload: one 128-token prompt and one 8-token prompt, four output tokens
  each.
- Scheduler: 32-token prefill budget, 8-token chunk size, batch size 2.
- Method: one warmup, three complete repetitions, CUDA synchronization before
  timing and after completion; medians reported.

## Root cause

Insertion-order scheduling maximizes long-prompt prefill continuity but lets a
short request wait behind the long prompt. Fair round-robin removes starvation
but creates a mixed long/short prefill pass and more scheduler/model work.
Adaptive short-request isolation removes that mixed pass, but deliberately
defers long-prompt work for one scheduler step. The result is a Pareto trade-off
between short TTFT and aggregate latency/throughput, not a missing correctness
guard.

## Strategies measured

| Strategy | Throughput (tok/s) | p95 TTFT (ms) | Short TTFT (ms) | p95 inter-token (ms) | Decision |
|---|---:|---:|---:|---:|---|
| Insertion / FCFS baseline | 33.87 | 171.82 | 171.82 | 36.73 | Best aggregate result; short-request starvation |
| Fair round robin | 26.48 | 249.60 | 59.26 | 51.41 | Rejected as default; high mixed-pass cost |
| Adaptive short isolation | 29.24 | 220.60 | 30.33 | 57.41 | Retained opt-in; best short TTFT |

Adaptive improves short TTFT by 48.8% versus fair and 82.3% versus insertion,
while recovering 10.4% throughput versus fair. It does not beat insertion on
aggregate throughput or p95 TTFT.

## Promotion decision

**Optimization gate: plateau proven for this workload; adaptive remains opt-in.**

Three materially different scheduling strategies were implemented and measured
under identical conditions. No strategy dominates the others: insertion is the
throughput/aggregate-latency frontier, while adaptive is the short-request
latency frontier. Changing the default to adaptive would make the common
aggregate case worse, and changing it to fair would worsen both aggregate
metrics. The implementation therefore keeps insertion as the default and
retains adaptive for latency-sensitive deployments.

## Regression and verification evidence

- Python 3.11: 178 passed, 5 skipped.
- Python 3.10 CUDA environment: 178 passed, 5 skipped.
- Black, flake8, and CI checks passed.
- Adaptive isolation, cancellation, failure cleanup, and budget behavior are
  covered by scheduler tests.

## Remaining blocker and next experiment

The result is not a universal model-serving optimum because the real-model
comparison used a tiny integration model. The next owner is the NanoServe
optimization phase: rerun the same three-policy matrix with TinyLlama-1.1B on
the RTX 3050, then test workload-aware isolation thresholds across at least
short prompts of 4, 8, 16, and 32 tokens. Do not promote adaptive globally
unless that matrix preserves its short-TTFT benefit without an unacceptable
aggregate regression.

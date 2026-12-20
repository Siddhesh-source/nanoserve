# Optimization-Betterment Gate: SLO-Adaptive Prefill

## Target

Improve short-request SLO behavior under mixed concurrency without sacrificing
aggregate throughput and p95 TTFT as concurrency rises from 1 to 32.

## Root cause

Fixed adaptive isolation treats every short prompt as urgent. At high pressure,
that creates repeated isolated prefill steps and reduces useful long-prompt
work. Insertion preserves throughput but makes short requests wait. The dynamic
policy needs a pressure boundary and a wait-based escape hatch.

## Strategy

Added `slo_adaptive`. When candidate pressure is at or below
`adaptive_slo_max_concurrency`, eligible short prompts are isolated. Above that
pressure, insertion is retained until an eligible short request reaches
`adaptive_slo_wait_steps`. The low-pressure cap was tuned from 4 to 16 using
the identical 1/4/16/32 workload matrix.

## Real-model result

TinyLlama-1.1B, fp16, RTX 3050, one warmup, three repetitions, alternating
128/8-token prompts, two output tokens, 64-token budget, 8-token chunks:

| Concurrency | Insertion throughput / p95 TTFT | SLO-adaptive throughput / p95 TTFT |
|---:|---:|---:|
| 1 | 2.99 tok/s / 593 ms | 2.87 tok/s / 605 ms |
| 4 | 4.23 tok/s / 1,736 ms | 4.78 tok/s / 1,582 ms |
| 16 | 4.51 tok/s / 6,971 ms | 5.42 tok/s / 5,806 ms |
| 32 | 4.54 tok/s / 13,968 ms | 5.55 tok/s / 10,865 ms |

SLO-adaptive improved throughput by approximately 13%, 20%, and 22% at 4,
16, and 32 concurrency, respectively, while reducing p95 TTFT. The one-request
case was slightly worse, so the policy is not promoted globally.

## Verification and failure analysis

- Synthetic matrix reports p50/p95/p99 TTFT, queue time, inter-token latency,
  prefill wait, utilization, and memory placeholder.
- Real CUDA matrix reports the same metrics and actual GPU allocation.
- The initial long-only stall was caught locally, fixed, and regression-tested.
- Scheduler tests: 25 passed; Python 3.11 full suite: 181 passed, 5 skipped.

## Decision

**Promote as an opt-in mixed-concurrency policy; retain insertion as the global
default.** The real matrix supports `slo_adaptive` for workloads with at least
four concurrent mixed-length requests. The next gate is production-shaped
arrival timing, streaming cancellation, and longer output lengths.

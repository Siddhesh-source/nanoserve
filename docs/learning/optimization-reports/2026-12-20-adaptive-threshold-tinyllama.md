# Optimization-Betterment Gate: Workload-Aware Adaptive Threshold

## Target and controlled workload

The target was to preserve adaptive's short-request TTFT improvement while
recovering insertion's aggregate throughput and p95 TTFT. The comparison used
TinyLlama-1.1B-Chat on the local RTX 3050 Laptop GPU, fp16, one warmup, three
repetitions, CUDA synchronization, one 128-token prompt, one 8-token prompt, a
32-token budget, an 8-token chunk size, and four generated tokens. Median GPU
allocation was 2,213.96 MiB.

## Root cause

The fixed threshold controls whether the short request is isolated. A threshold
below the short prompt length behaves like insertion and preserves aggregate
throughput, while a threshold at or above the short prompt length isolates the
request and delays long-prompt work. This is an explicit latency-throughput
frontier, not a cache-capacity or correctness defect.

## Measured threshold matrix

| Policy / threshold | Throughput (tok/s) | p95 TTFT (ms) | Short TTFT (ms) | p95 inter-token (ms) | p95 wait (steps) |
|---|---:|---:|---:|---:|---:|
| insertion | 7.37 | 763.26 | 763.26 | 197.51 | 4 |
| fair | 6.03 | 1,093.05 | 260.82 | 228.73 | 0 |
| adaptive / 4 | 7.52 | 771.84 | 771.84 | 178.57 | 4 |
| adaptive / 8 | 6.65 | 973.19 | 143.87 | 222.04 | 1 |
| adaptive / 16 | 6.98 | 936.32 | 141.13 | 220.09 | 1 |

Threshold 4 is the aggregate frontier but provides no short-request isolation.
Thresholds 8 and 16 reduce short TTFT by about 80% versus insertion, but raise
aggregate p95 TTFT and reduce throughput. No threshold dominates both goals.

## Implementation and verification

- Added `adaptive_short_threshold` with validation and backward-compatible
  default behavior.
- Added scheduler coverage proving a threshold can prevent medium-prompt
  isolation while preserving the long-request path.
- Extended synthetic and real-model benchmarks to sweep default, 4, 8, and 16.
- Focused scheduler tests: 22 passed.
- TinyLlama GPU run completed without a VRAM blocker.

## Decision

**Optimization plateau for this workload; retain configurable opt-in behavior.**
The default remains insertion because no tested threshold improves both
aggregate and short-request objectives. Adaptive threshold selection is now an
explicit deployment control rather than an undocumented constant.

## Next experiment

Use live queue composition and request-class SLOs to choose a threshold, then
measure 1/4/16/32 concurrent mixed requests on TinyLlama. A threshold should be
promoted only if it improves the declared SLO without an unacceptable
aggregate-throughput regression.

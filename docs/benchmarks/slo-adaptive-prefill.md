# SLO-Adaptive Prefill Scheduling

## Question

Can a scheduler use queue pressure and prefill wait steps to preserve short
request latency at low concurrency while avoiding the throughput cost of
isolating every short request at high concurrency?

## Implementation

`PrefillDecodeScheduler` now supports an explicit `slo_adaptive` policy. It
uses insertion-order prefill when pressure is above
`adaptive_slo_max_concurrency` and no short request has reached its wait SLO.
It isolates eligible short prompts when pressure is low or when a short request
has waited at least `adaptive_slo_wait_steps`. The default pressure cap is 16;
existing insertion, fair, and adaptive policies are unchanged.

## Reproduction

```bash
# Synthetic policy matrix, concurrency 1/4/16/32
python -m benchmarks.slo_prefill --output results/slo_prefill.csv

# Real TinyLlama CUDA matrix, one warmup and three repetitions
python -m benchmarks.slo_prefill_real \
  --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
  --warmups 1 --repetitions 3 \
  --output results/slo_prefill_real.csv
```

## Recorded TinyLlama RTX 3050 result

Hardware was an RTX 3050 Laptop GPU with 4 GB VRAM. The model ran in fp16 with
one warmup and three repetitions. Each concurrency case alternated 128-token
and 8-token prompts, generated two tokens per request, used a 64-token prefill
budget and 8-token chunks, and synchronized CUDA before and after timing.

| Concurrency / policy | Throughput (tok/s) | p50 TTFT (ms) | p95 TTFT (ms) | p99 TTFT (ms) | p95 inter-token (ms) | p95 wait (steps) | Utilization |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 / insertion | 2.99 | 593.19 | 593.19 | 593.19 | 97.03 | 0 | 0.67 |
| 1 / slo_adaptive | 2.87 | 605.36 | 605.36 | 605.36 | 91.59 | 0 | 0.67 |
| 4 / insertion | 4.23 | 1,735.83 | 1,735.85 | 1,735.85 | 424.16 | 4 | 0.63 |
| 4 / slo_adaptive | 4.78 | 909.06 | 1,582.09 | 1,582.09 | 349.49 | 3 | 0.67 |
| 16 / insertion | 4.51 | 4,571.02 | 6,970.59 | 6,970.59 | 429.45 | 16 | 0.55 |
| 16 / slo_adaptive | 5.42 | 1,284.94 | 5,806.21 | 5,806.21 | 513.77 | 15 | 0.56 |
| 32 / insertion | 4.54 | 7,807.89 | 13,968.42 | 13,968.43 | 421.66 | 31 | 0.54 |
| 32 / slo_adaptive | 5.55 | 1,826.90 | 10,864.70 | 11,437.37 | 641.65 | 30 | 0.59 |

GPU allocation was approximately 2.21 GiB. SLO-adaptive improved throughput and
p95 TTFT versus insertion at 4, 16, and 32 concurrent requests. The one-request
case was close and slightly favored insertion, so SLO-adaptive is recommended
for mixed-concurrency workloads but is not made the global default.

## Limitations

This is one TinyLlama workload with alternating prompt lengths and two output
tokens. The policy has not yet been tested with production arrival processes,
deadline classes, streaming cancellation, or longer output lengths. Synthetic
results isolate scheduling and must not be treated as model throughput.

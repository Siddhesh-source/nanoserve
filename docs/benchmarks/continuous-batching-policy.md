# Scheduler Policy: Continuous versus Static Batching

## Question

Does refilling a batch when a variable-length request completes improve
throughput over fixed static groups?

## Workload and method

- Request counts: 1, 4, 16, and 32
- Scheduler batch size: 4
- Workload: deterministic uneven generation lengths
- Repetitions: 3, using the median timing
- Comparison: same workload and synthetic CPU step function for both policies
- Command: `python -m benchmarks.throughput --output-dir results`

Static batching waits for the slowest request in each fixed group. Continuous
batching admits waiting requests when a slot becomes available. The benchmark
isolates this scheduling policy and deliberately does not use model weights.

## Recorded result

| Requests | Continuous | Static | Speedup |
|---:|---:|---:|---:|
| 1 | 2,491.0 tok/s | 2,602.5 tok/s | 0.96x |
| 4 | 5,049.0 tok/s | 4,416.9 tok/s | 1.14x |
| 16 | 6,870.4 tok/s | 4,254.1 tok/s | 1.62x |
| 32 | 6,697.1 tok/s | 4,476.0 tok/s | 1.50x |

Chart: [`continuous_batching_throughput.png`](../../results/continuous_batching_throughput.png).

## Interpretation and limits

The single-request point is parity because there is no slot to refill. The
advantage appears when request lengths differ and concurrency creates useful
replacement work. These are synthetic policy measurements, not transformer or
GPU throughput claims. The real GPU page is the source for model-serving claims.

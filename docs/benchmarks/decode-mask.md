# Decode attention-mask construction

## Question

Can vectorized attention-mask and position construction reduce Python control
overhead in high-concurrency generic decode without changing the mask values?

## Workload and method

- Evidence class: CPU microbenchmark, not end-to-end model throughput.
- Hardware: local Windows CPU; CUDA was unavailable in this environment.
- Dtype: `int64`, matching the backend mask and position tensors.
- Batch sizes: 1, 4, 16, and 32.
- Sequence lengths: deterministic variable lengths `8 + ((index * 7) % 25)`.
- Warmups: 5; measured repetitions: 20; each timing repeats the operation 20
  times.
- Command: `python -m benchmarks.decode_mask --output results/decode_mask.json`

## Result

The vectorized path produced byte-for-byte equal masks and positions. One local
run measured:

| Batch | Legacy median | Vectorized median | Improvement |
|---:|---:|---:|---:|
| 1 | 0.0306 ms | 0.0568 ms | -85.6% |
| 4 | 0.0996 ms | 0.0500 ms | 49.9% |
| 16 | 0.3546 ms | 0.0478 ms | 86.5% |
| 32 | 0.6668 ms | 0.0486 ms | 92.7% |

## Interpretation

The change removes a row-by-row Python loop and materially reduces mask setup
cost for batches of four or more on this CPU. Batch-one setup is slower, but it
is a small absolute cost and does not alter model execution. This is a narrow
control-overhead result, not proof that NanoServe now reaches the vLLM target.

## Limitations and next measurement

The benchmark excludes model forward time, KV movement, sampling, and scheduler
work. CUDA synchronization and the same TinyLlama 1/4/16/32 vLLM comparison are
required before promotion as an end-to-end serving optimization.

# Scheduler-integrated quantization benchmark

## What this measures

This benchmark runs the real `PrefillDecodeScheduler`, `HuggingFaceBackend`,
and `PagedKVCache` for fp16, portable int8, native int8 GEMM, and bitsandbytes.
It uses 128-token prompts, four generated tokens, insertion prefill policy,
and concurrency 1, 4, and 16. Timing is synchronized on the RTX 3050.

This is end-to-end NanoServe scheduler evidence for the selected workload. It
is not a production SLO claim for other arrival patterns or output lengths.

## Reproduction

```powershell
$env:PYTHONPATH = (Get-Location).Path
py -3.10 -m benchmarks.quantization_scheduler `
  --warmups 1 --repetitions 3 `
  --output results/quantization_scheduler.csv
```

## RTX 3050 result

Values are averages of three measured repetitions after one warmup.

| Concurrency | Variant | Throughput tok/s | p95 TTFT | p95 inter-token | Peak GPU memory |
|---:|---|---:|---:|---:|---:|
| 1 | fp16 | 5.42 | 461 ms | 104 ms | 2,487 MB |
| 1 | portable int8 | 4.39 | 581 ms | 118 ms | 1,613 MB |
| 1 | native int8 GEMM | 3.69 | 694 ms | 152 ms | 1,613 MB |
| 1 | bitsandbytes | 3.62 | 612 ms | 194 ms | 1,587 MB |
| 4 | fp16 | 8.45 | 1,415 ms | 180 ms | 2,568 MB |
| 4 | portable int8 | 7.72 | 1,488 ms | 225 ms | 1,669 MB |
| 4 | native int8 GEMM | 7.40 | 1,560 ms | 219 ms | 1,669 MB |
| 4 | bitsandbytes | 6.25 | 1,817 ms | 280 ms | 1,669 MB |
| 16 | fp16 | 9.18 | 5,778 ms | 460 ms | 2,888 MB |
| 16 | portable int8 | 8.54 | 6,190 ms | 494 ms | 1,989 MB |
| 16 | native int8 GEMM | 8.21 | 6,417 ms | 503 ms | 1,989 MB |
| 16 | bitsandbytes | 8.60 | 6,043 ms | 515 ms | 1,989 MB |

Every row ended with zero allocated KV blocks and zero logical KV tokens after
the benchmark cleared the prefix index. This validates cleanup for the tested
completion path.

## Interpretation

The batch-16 full-forward proxy showed bitsandbytes at 7,425 tok/s versus
5,674 tok/s for fp16. That advantage disappeared in the scheduler: bitsandbytes
reached 8.60 tok/s versus 9.18 tok/s for fp16, was 4.6% worse in p95 TTFT,
and was 12.0% worse in p95 inter-token latency. It reduced peak memory by
about 31% at concurrency 16.

The scheduler's KV-cache work, per-step decode, and request lifecycle overhead
change the trade-off. Bitsandbytes is therefore retained as an opt-in memory
backend, not promoted for throughput or latency.

## Limitations

- One fixed insertion-policy workload was tested.
- Prompts and output lengths are fixed rather than sampled from an arrival
  distribution.
- Cancellation, streaming disconnects, and multi-tenant isolation are not
  included in this benchmark.
- The result is local RTX 3050 evidence and does not generalize to other GPUs.

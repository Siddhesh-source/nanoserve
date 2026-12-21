# Quantized serving stress benchmark

## Purpose

This benchmark closes the gap between isolated quantization measurements and
request-serving behavior. It replays staggered arrivals through the real
`PrefillDecodeScheduler`, `HuggingFaceBackend`, and `PagedKVCache`, while
cancelling four requests during generation. The workload uses 128-token
prompts and four generated tokens per request on the local RTX 3050.

It is a controlled lifecycle stress test, not a production traffic trace. Its
value is that every backend is exercised through admission, prefill, decode,
cancellation, completion, and cache cleanup.

## Reproduction

```powershell
$env:PYTHONPATH = (Get-Location).Path
py -3.10 -m benchmarks.quantization_serving_stress `
  --warmups 1 --repetitions 3 `
  --variants floating_point,portable_int8,cuda_int8_gemm,bitsandbytes `
  --concurrencies 4,16 --max-new-tokens 8 `
  --output results/quantization_serving_stress.csv
```

The committed local evidence below used one repetition and four generated
tokens to fit the RTX 3050 development budget. The script defaults to eight
tokens for the intended longer-output run. The raw CSV is a generated artifact
and is not committed.

## RTX 3050 evidence

| Backend | Concurrency | Throughput (tok/s) | Completed | Cancelled | p95 TTFT (ms) | p95 inter-token (ms) | Batch utilization | Peak memory (MB) | Cleanup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fp16 | 4 | 5.08 | 3 | 1 | 2,682.4 | 99.9 | 75% | 2,567.8 | pass |
| portable int8 | 4 | 5.86 | 3 | 1 | 1,910.3 | 238.0 | 75% | 1,657.2 | pass |
| native int8 GEMM | 4 | 9.48 | 3 | 1 | 1,035.6 | 187.4 | 75% | 1,656.2 | pass |
| bitsandbytes | 4 | 2.68 | 3 | 1 | 5,291.4 | 107.7 | 75% | 1,653.2 | pass |
| fp16 | 16 | 14.19 | 12 | 4 | 888.5 | 888.6 | 30% | 2,567.8 | pass |
| portable int8 | 16 | 12.06 | 12 | 4 | 1,377.9 | 928.0 | 30% | 1,659.9 | pass |
| native int8 GEMM | 16 | 11.98 | 12 | 4 | 974.7 | 972.5 | 30% | 1,659.9 | pass |
| bitsandbytes | 16 | 3.68 | 12 | 4 | 3,912.6 | 3,912.7 | 30% | 1,653.2 | pass |

### What the numbers show

The cancellation contract is deterministic: concurrency 4 submits four
requests, cancels one, and completes three; concurrency 16 submits sixteen,
cancels four, and completes twelve. All eight rows ended with zero allocated
KV blocks and zero logical KV tokens. This is direct evidence that cancellation
and completion paths release request state under this workload.

At concurrency 4, native int8 GEMM reached 9.48 tok/s, 86.7% above fp16,
while using 35.5% less peak GPU memory. That advantage did not carry cleanly
to concurrency 16: native int8 reached 11.98 tok/s versus fp16 at 14.19 tok/s.
The likely serving bottleneck is per-step scheduling and decode overhead rather
than weight projection alone; this benchmark does not claim a universal kernel
ranking.

Both int8 paths reduced peak memory by about 35% compared with fp16. Portable
int8 was 15.0% slower than fp16 at concurrency 16 and had 55.1% higher p95
TTFT. Bitsandbytes was the weakest serving result here: 74.1% below fp16
throughput at concurrency 16 and 340.3% higher p95 TTFT, despite the memory
reduction. It remains an opt-in memory experiment, not a default backend.

The 30% utilization at concurrency 16 is an important diagnostic. The replay
introduces four-request waves and cancellations, so it intentionally does not
keep all batch slots full. It demonstrates lifecycle behavior, not ideal
steady-state throughput. A production arrival trace and a longer-output run
are still required before making capacity claims.

## Harness correctness and root-cause fix

The first complete-matrix attempt failed before writing results. The arrival
map accidentally computed request IDs from the absolute scheduler step, so the
second wave submitted IDs 8–11 instead of 4–7. The new bounded drain guard
reported the exact missing IDs rather than hanging indefinitely. The map now
uses the wave index (`step // 2`) and the focused concurrency-16 rerun passes.

Each backend now starts from a fresh model. Quantized variants are explicitly
quantized before backend selection; this prevents a backend-only invocation
from silently measuring fp16 layers. The benchmark also prints case progress
and fails with waiting/running/submitted diagnostics if a replay cannot drain.

## Decision and follow-up

No quantized backend is promoted as the universal default from this result.
Native int8 GEMM is the strongest candidate for further kernel work because it
won the small-concurrency case and retained the memory benefit. The next
measurement should use multiple repetitions, a real arrival distribution,
longer generation, and profiler traces that separate scheduler, attention, and
linear-layer time. Bitsandbytes should be revisited only if its launch overhead
is reduced or a larger GPU changes the trade-off.

## Limitations

- One RTX 3050, one model, one prompt template, and one repetition are shown.
- Four generated tokens are shown because the local full matrix is expensive;
  the default command is eight tokens.
- The arrival/cancellation plan is deterministic and is not a production trace.
- No quality comparison is performed here; quantization correctness is covered
  by the quantization test suite and prior benchmark pages.

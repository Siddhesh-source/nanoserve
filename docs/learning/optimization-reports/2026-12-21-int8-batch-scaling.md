# Optimization-Betterment Gate: Int8 batch scaling

## Target and workload

Target: determine whether integer backends can amortize per-layer launch and
conversion overhead at realistic concurrent prefill sizes.

Workload: TinyLlama 1.1B, fp16, RTX 3050 Laptop GPU with 4 GB VRAM, 128-token
inputs, batch sizes 1/4/16, one warmup, three synchronized repetitions, and
the same model and calibration set for fp16, portable int8, native int8 GEMM,
and bitsandbytes.

## Root-cause result

Single-sequence measurements penalized integer paths because each layer paid
fixed launch and conversion costs. Larger batches amortized some of those
costs. bitsandbytes crossed the fp16 aggregate-throughput line only at batch
16; the native `torch._int_mm` path did not.

## Evidence

| Batch | fp16 aggregate tok/s | Portable int8 | Native int8 GEMM | bitsandbytes int8 |
|---:|---:|---:|---:|---:|
| 1 | 1,544 | 1,385 | 682 | 955 |
| 4 | 5,676 | 3,600 | 2,546 | 2,974 |
| 16 | 5,674 | 4,870 | 2,808 | 7,425 |

At batch 16, bitsandbytes gained 30.9% aggregate throughput over fp16 and
retained the 44.0% model-storage reduction. It still had lower per-sequence
throughput and loses at lower concurrency.

## Decision

Promote bitsandbytes only as an **opt-in high-concurrency prefill candidate**.
Do not change the default backend. The result does not close the serving
optimization gate because it excludes scheduler admission, KV-cache movement,
TTFT, inter-token latency, and cancellation.

## Next experiment

Run the same variants through the continuous scheduler at 1/4/16 concurrent
requests, with TTFT, inter-token latency, aggregate throughput, GPU memory,
and cancellation cleanup. Promotion requires a Pareto improvement that does
not damage low-concurrency SLOs.

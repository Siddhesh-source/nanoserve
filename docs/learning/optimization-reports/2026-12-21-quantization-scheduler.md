# Optimization-Betterment Gate: Scheduler-integrated quantization

## Target and workload

Target: determine whether the batch-16 bitsandbytes prefill-proxy gain remains
when NanoServe performs request admission, paged KV allocation, prefill,
decode, completion, and cleanup.

Workload: TinyLlama 1.1B, fp16, RTX 3050 Laptop GPU with 4 GB VRAM, insertion
prefill policy, 128-token prompts, four output tokens, concurrency 1/4/16,
one warmup, and three synchronized repetitions. Variants were fp16, portable
int8, native int8 GEMM, and bitsandbytes.

## Evidence

At concurrency 16:

| Variant | Throughput | p95 TTFT | p95 inter-token | Peak GPU memory |
|---|---:|---:|---:|---:|
| fp16 | 9.18 tok/s | 5,778 ms | 460 ms | 2,888 MB |
| Portable int8 | 8.54 tok/s | 6,190 ms | 494 ms | 1,989 MB |
| Native int8 GEMM | 8.21 tok/s | 6,417 ms | 503 ms | 1,989 MB |
| bitsandbytes | 8.60 tok/s | 6,043 ms | 515 ms | 1,989 MB |

Bitsandbytes reduced peak memory by about 31% but was 6.3% slower in aggregate
throughput than fp16, 4.6% worse in p95 TTFT, and 12.0% worse in p95
inter-token latency. All 12 variant/concurrency rows cleaned up successfully.

## Root-cause interpretation

The earlier batch matrix measured a single full forward and counted input
tokens as throughput. The scheduler adds paged-KV writes, request lifecycle
transitions, and four decode steps. Those costs erase the bitsandbytes
prefill-only advantage on this workload.

## Decision

Serving throughput and latency promotion is **NO-GO**. Bitsandbytes remains an
opt-in memory-saving backend for workloads that cannot fit in fp16. The next
experiment is cancellation/arrival-process coverage and longer output lengths,
not a default switch based on the prefill proxy.

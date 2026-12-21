# Quantized serving optimization gate

## Gate objective

The stress benchmark showed that quantization wins in isolated prefill can
disappear in serving. This gate therefore measured stage attribution, tested
the direct paged Llama decode path, and evaluated a memory-for-latency cache for
small-batch quantized decode.

## Stage attribution

`quantization_serving_stress.py --profile-stages` synchronizes around prefill
and decode and records `prefill_stage_ms`, `decode_stage_ms`, and
`scheduler_control_ms`. These numbers are diagnostic only: synchronization
adds measurement overhead and must not be used as throughput results.

On the RTX 3050 at concurrency 16, eight generated tokens, and the controlled
arrival/cancellation workload, the synchronized profile showed:

| Backend | Prefill stage | Decode stage | Scheduler control | Peak memory |
|---|---:|---:|---:|---:|
| fp16 | 11,507.7 ms | 4,514.9 ms | 7.6 ms | 2,595.6 MB |
| native int8 GEMM | 7,070.1 ms | 5,148.6 ms | 6.9 ms | 1,713.2 MB |

The scheduler itself is not the dominant cost in this case. Native int8
improves prefill but makes decode slower because small decode batches do not
benefit from the fused GEMM path and still pay quantized-layer overhead.

## Candidate results

### Direct paged Llama decode

The direct path is already correctness-tested, but it measured 4.56 tok/s at
concurrency 16 versus 14.19 tok/s for the generic path in the same four-token
control. It is rejected for default serving because Python-side layer
orchestration and paged-attention staging dominate its potential cache benefit.

### Batched past reconstruction

Replacing per-request past reconstruction with a directly batched tensor was
functionally correct but did not produce a stable end-to-end gain. A repeated
baseline comparison varied by several percent and the candidate was removed
rather than promoted without a clear win.

### Dequantized-weight cache

An opt-in dense-weight cache was tested for native int8 decode fallback:

| Mode | Throughput | p95 TTFT | Peak memory |
|---|---:|---:|---:|
| No cache | 6.106 tok/s | 2,135.4 ms | 1,671.0 MB |
| Cached weights | 6.013 tok/s | 2,220.6 ms | 3,515.3 MB |

It was rejected: throughput fell 1.5%, p95 TTFT worsened, and memory more
than doubled. It is not suitable for the 4 GB development GPU.

## Decision

No production serving path is changed by this gate. The direct path and
dequantized cache are explicit no-go results. Native int8 remains an opt-in
prefill/memory candidate, not the default backend. The reusable improvement is
stage-level profiling in the stress benchmark, which prevents future work from
optimizing scheduler code when model execution is the actual bottleneck.

## Next optimization target

The next substantive optimization should target quantized decode execution:
fused activation quantization plus projection, or a mature backend that handles
small decode batches efficiently. It should be evaluated at concurrency 1/4/16
with token parity, p95 latency, memory, and three repeated end-to-end runs.

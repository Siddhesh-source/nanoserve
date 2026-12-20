# Optimization-Betterment Gate: Weight-only int8 quantization

## Target and exact baseline

Target: reduce model weight memory while preserving deterministic inference
quality, without promoting a slower reference path as a serving speedup.

Workload: TinyLlama/TinyLlama-1.1B-Chat-v1.0, fp16 on an RTX 3050 Laptop GPU
with 4 GB VRAM, one warmup, three synchronized full-forward repetitions, and
four fixed short calibration sentences. The baseline is the unmodified
floating-point model in the same process.

## Classification and root cause

The result is a memory win and a latency regression. The regression is caused
by `QuantizedLinear.forward`: it converts every int8 weight tensor back to the
input dtype on every call, then invokes ordinary `F.linear`. This is model
execution overhead, not scheduler, cache movement, or measurement noise.

## Strategy selected

The phase implements the portable baseline recommended for a correctness-first
project: symmetric per-output-channel int8 weights with float32 scales. The
representation is easy to serialize, device-transfer, test, and compare with
Hugging Face behavior.

The design is consistent with the larger quantization literature, while not
claiming to implement those algorithms: LLM.int8() motivates mixed-precision
outlier handling, GPTQ motivates calibration-aware weight-only quantization,
and AWQ motivates protecting salient weights. Those are candidates for the
next accelerator-quality phase, not hidden behavior in this implementation.

References: [LLM.int8()](https://arxiv.org/abs/2208.07339),
[GPTQ](https://arxiv.org/abs/2210.17323), and
[AWQ](https://arxiv.org/abs/2306.00978).

## Before/after evidence

| Metric | Floating point | Portable int8 | Change |
|---|---:|---:|---:|
| Whole-model storage | 2,200,099,584 B | 1,232,792,320 B | -44.0% |
| Calibration perplexity | 51.3205 | 51.5024 | +0.35% |
| Median forward latency | 71.3 ms | 107.9 ms | +51.4% |
| Forward throughput | 14.02/s | 9.27/s | -33.9% |

## Optimization decision

The portable path is **promoted for memory-constrained experiments only** and
remains opt-in. Caching dequantized weights was rejected conceptually because
it restores a second floating-point copy and defeats the memory objective.
Keeping the default fp16 path was rejected as a solution because it does not
address the 4 GB weight-capacity constraint.

The remaining latency issue is an external backend blocker: this Windows
environment has neither bitsandbytes nor torchao available, and the current
implementation has no fused int8 CUDA GEMM. The owner is NanoServe's next
optimization phase. The next experiment is to implement or enable one fused
backend, then rerun the identical TinyLlama calibration, memory, and latency
matrix against this CSV baseline.

## Tests

- 9 quantization unit tests passed.
- 191 full Python 3.11 tests passed; 5 skipped.
- Black and flake8 passed.
- RTX 3050 benchmark completed after correcting default output-head
  exclusion.

## Promotion status

**Memory promotion: PASS. Latency promotion: NO-GO.** The limitation is
reproducible, documented, and assigned to the fused-int8 follow-up rather than
being hidden behind an aggregate metric.

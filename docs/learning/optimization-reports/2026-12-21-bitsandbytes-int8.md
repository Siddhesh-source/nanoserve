# Optimization-Betterment Gate: Optional bitsandbytes int8 backend

## Target and baseline

Target: find a mature implementation that improves on the portable int8
latency while preserving its 1.23 GB model storage footprint.

Workload: TinyLlama 1.1B, fp16, RTX 3050 Laptop GPU with 4 GB VRAM, one
warmup, three synchronized repetitions, 128 repeated prompt tokens, and the
same four-sentence calibration set used by the previous phase.

## Root-cause analysis

The local native int8 path is dominated by per-layer launch and activation
quantization overhead. bitsandbytes supplies optimized CUDA primitives, but
the model still invokes one vectorwise quantization, integer matmul, and
dequantization sequence per linear layer. The overhead remains larger than
the fp16 path for this model and batch shape.

## Implemented strategy

The optional backend uses bitsandbytes vectorwise activation quantization,
`int8_linear_matmul`, and `int8_mm_dequant`. NanoServe's qweights and scales
remain the stored representation. The import is lazy, so users without the
optional extra retain the existing behavior.

## Evidence

| Variant | Median forward | Storage | Calibration perplexity |
|---|---:|---:|---:|
| fp16 | 65.1 ms | 2.20 GB | 51.3205 |
| Portable int8 | 93.5 ms | 1.23 GB | 51.5024 |
| Native int8 GEMM | 151.4 ms | 1.23 GB | 51.5024 |
| bitsandbytes int8 | 151.3 ms | 1.23 GB | 46.3053 |

The lower bitsandbytes calibration value is not promoted as a quality result;
the calibration set is too small and the output is approximate.

## Decision

bitsandbytes is **kept optional and opt-in**. It is a valid compatibility
backend and passes CUDA layer parity, but it fails the latency promotion gate
on the target hardware. Installing a dependency without a measured gain would
not improve NanoServe's default serving path.

The next experiment is a larger-batch end-to-end serving benchmark or a fused
activation-quantization/projection kernel that can reduce the per-layer launch
count.

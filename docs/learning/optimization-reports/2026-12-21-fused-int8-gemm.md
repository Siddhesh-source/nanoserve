# Optimization-Betterment Gate: Fused CUDA int8 GEMM

## Target and baseline

Target: reduce the 107.9 ms portable-int8 forward latency measured in the
previous phase without giving back the 44% whole-model storage reduction.

Workload: TinyLlama 1.1B, fp16, RTX 3050 Laptop GPU with 4 GB VRAM, one
warmup, three synchronized repetitions, fixed four-sentence quality set, and
full-forward timing at 128 repeated prompt tokens. An 8-token control tests
decode-shaped small matrices.

## Root-cause analysis

The portable path reconstructs every weight. The fused strategy removes that
reconstruction, but introduces activation quantization and one `torch._int_mm`
launch per linear layer. At this model size, launch and conversion overhead
dominates the integer arithmetic, especially for short matrices.

## Implemented strategy

`QuantizedLinear` now supports `int8_gemm`: inputs are quantized per token,
int8 weights are multiplied with `torch._int_mm`, and int32 output is rescaled
by activation and per-output-channel weight scales. Internal padding handles
the primitive's multiple-of-eight dimensions. A 32-row guard keeps small
decode-shaped work on the reference path, and unsupported runtime/device
conditions fall back safely.

This follows the practical direction of integer GEMM systems, but does not
claim the fused kernels or calibration methods from LLM.int8(), GPTQ, AWQ, or
production runtimes. Those remain comparison candidates.

## Evidence

| Workload | fp16 | Portable int8 | CUDA int8 GEMM |
|---|---:|---:|---:|
| 128-token prefill | 67.7 ms | 95.2 ms | 154.8 ms |
| 8-token control | 78.5 ms | 112.3 ms | 105.3 ms |

Storage remained 1,232,792,320 bytes for both int8 variants versus
2,200,099,584 bytes for fp16. Calibration perplexity was 51.3205 for fp16 and
51.5024 for both int8 paths in the recorded 128-token run.

## Optimization decision

The backend is **correctness-passed but latency-no-go** and remains opt-in.
The 32-row guard is promoted as a safety optimization because it avoids the
worst small-workload overhead, but the fused path is not the default.

Three alternatives remain open rather than being guessed at: fuse activation
quantization into the projection kernel, use a mature backend such as torchao,
bitsandbytes, or TensorRT, and benchmark a larger batch where integer GEMM can
amortize launches. The next experiment must use the same baseline and include
end-to-end scheduler throughput before any promotion decision.

## Tests

- CUDA parity, fallback, padding, validation, and shape tests passed.
- Black and flake8 passed.
- Python 3.10 focused suite: 12 passed.
- RTX 3050 short and 128-token benchmarks completed.

## Promotion status

**Fallback safety: PASS. Memory preservation: PASS. Latency promotion: NO-GO.**

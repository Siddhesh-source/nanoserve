# Weight-only int8 quantization

## What this measures

This benchmark compares the default floating-point TinyLlama model with
NanoServe's portable, per-output-channel int8 weight-only representation. It
measures model storage, perplexity on a fixed four-sentence calibration set,
and synchronized full-forward latency.

The quantized layer is a reference implementation. It stores compact int8
weights but dequantizes each layer during every forward pass. It is therefore
portable and testable, but is not an optimized CUDA int8 kernel.

## Reproduction

```powershell
$env:PYTHONPATH = (Get-Location).Path
py -3.10 -m benchmarks.quantization `
  --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 `
  --device cuda --warmups 1 --repetitions 3 `
  --output results/quantization.csv
```

Hardware and software: RTX 3050 Laptop GPU, 4 GB VRAM, CUDA PyTorch
2.7.1+cu118, TinyLlama 1.1B, fp16 execution, one warmup, and three timed
repetitions.

## Recorded result

| Variant | Whole-model storage | Calibration perplexity | Median forward | Forward throughput |
|---|---:|---:|---:|---:|
| Floating point | 2,200,099,584 B | 51.3205 | 71.3 ms | 14.02/s |
| Portable int8 weight-only | 1,232,792,320 B | 51.5024 | 107.9 ms | 9.27/s |

The quantized path replaced 154 linear layers; the default `lm_head` exclusion
keeps the language-model output head in floating point. Effective whole-model
storage fell by 44.0% (1.78x compression). Fixed calibration perplexity changed
by 0.18 points, about 0.35%; this narrow set is evidence of representation
fidelity, not a claim about broad downstream quality.

## Interpretation and decision

The phase succeeds as a memory optimization: it leaves substantially more room
for weights and concurrent KV-cache allocations on a 4 GB GPU. It does not
succeed as a latency optimization. Forward latency was 51.4% slower because
every invocation reconstructs floating-point weights before matrix
multiplication.

The optimization gate keeps this backend opt-in for memory-constrained
experiments. Caching dequantized weights would recover latency but give back
most of the memory reduction, so it is not a valid fix for this objective. The
next substantive optimization is a fused int8 GEMM backend using torchao,
bitsandbytes, TensorRT, or a custom CUDA kernel, measured against this
portable baseline with the same correctness checks.

## Limitations

- The calibration set contains four short hand-written sentences.
- The benchmark measures full forward passes, not end-to-end streaming with
  scheduler and KV-cache traffic.
- Float32 scales and floating-point non-linear layers make whole-model ratio
  lower than the ideal 4x int8 ratio.
- No claim is made that this reference path is faster than fp16.

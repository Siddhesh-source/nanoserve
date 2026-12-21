# Weight-only int8 quantization and fused GEMM

## What this measures

This benchmark compares the default floating-point TinyLlama model, the
portable per-output-channel int8 representation, and the opt-in CUDA int8 GEMM
backend. It measures model storage, perplexity on a fixed four-sentence
calibration set, and synchronized full-forward latency.

The quantized layer is a reference implementation. It stores compact int8
weights but dequantizes each layer during every forward pass. The CUDA backend
quantizes activations per token and uses integer accumulation without
reconstructing floating-point weights. It is guarded to workloads with at
least 32 rows because launch overhead dominates short decode-shaped matrices.

## Reproduction

```powershell
$env:PYTHONPATH = (Get-Location).Path
py -3.10 -m benchmarks.quantization `
  --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 `
  --device cuda --sequence-length 128 --warmups 1 --repetitions 3 `
  --output results/quantization.csv
```

Hardware and software: RTX 3050 Laptop GPU, 4 GB VRAM, CUDA PyTorch
2.7.1+cu118, TinyLlama 1.1B, fp16 execution, one warmup, and three timed
repetitions.

## Recorded result

| Variant | Whole-model storage | Calibration perplexity | Median forward | Forward throughput |
|---|---:|---:|---:|---:|
| Floating point | 2,200,099,584 B | 51.3205 | 67.7 ms | 14.76/s |
| Portable int8 weight-only | 1,232,792,320 B | 51.5024 | 95.2 ms | 10.50/s |
| CUDA int8 GEMM | 1,232,792,320 B | 51.5024 | 154.8 ms | 6.46/s |

The quantized path replaced 154 linear layers; the default `lm_head` exclusion
keeps the language-model output head in floating point. Effective whole-model
storage fell by 44.0% (1.78x compression). Fixed calibration perplexity changed
by 0.18 points, about 0.35%; this narrow set is evidence of representation
fidelity, not a claim about broad downstream quality.

## Interpretation and decision

The phase succeeds as a memory optimization: it leaves substantially more room
for weights and concurrent KV-cache allocations on a 4 GB GPU. It does not
succeed as a latency optimization at 128 prefill tokens. Forward latency was
128.6% slower than fp16 because the model launches a separate integer GEMM and
activation quantization operation for each linear layer. The fused backend was
6.2% faster than the portable reference at an 8-token control workload, but
remained 34.0% slower than fp16; this is not a serving promotion result.

The portable path's earlier short-prompt result was 51.4% slower because
every invocation reconstructs floating-point weights before matrix
multiplication.

The optimization gate keeps both quantized backends opt-in for
memory-constrained experiments. The CUDA backend is a correctness and
execution experiment, not the default. The next substantive optimization is
kernel fusion across activation quantization and the linear projection, or a
mature library backend such as torchao, bitsandbytes, or TensorRT, measured
against these baselines with the same correctness checks.

## Limitations

- The calibration set contains four short hand-written sentences.
- The benchmark measures full forward passes, not end-to-end streaming with
  scheduler and KV-cache traffic.
- Float32 scales and floating-point non-linear layers make whole-model ratio
  lower than the ideal 4x int8 ratio.
- No claim is made that this reference path is faster than fp16.

# Weight-only int8 quantization and fused GEMM

## What this measures

This benchmark compares the default floating-point TinyLlama model, the
portable per-output-channel int8 representation, the native CUDA int8 GEMM
backend, and the optional bitsandbytes backend. It measures model storage,
perplexity on a fixed four-sentence calibration set, and synchronized
full-forward latency.

The quantized layer is a reference implementation. It stores compact int8
weights but dequantizes each layer during every forward pass. The CUDA backend
quantizes activations per token and uses integer accumulation without
reconstructing floating-point weights. It is guarded to workloads with at
least 32 rows because launch overhead dominates short decode-shaped matrices.

## Reproduction

```powershell
$env:PYTHONPATH = (Get-Location).Path
py -3.10 -m pip install -e ".[quantization]"
py -3.10 -m benchmarks.quantization `
  --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 `
  --device cuda --sequence-length 128 --warmups 1 --repetitions 3 `
  --output results/quantization.csv

# Batch scaling under a prefill-shaped workload
py -3.10 -m benchmarks.quantization_batch `
  --sequence-length 128 --warmups 1 --repetitions 3 `
  --output results/quantization_batch.csv
```

Hardware and software: RTX 3050 Laptop GPU, 4 GB VRAM, CUDA PyTorch
2.7.1+cu118, TinyLlama 1.1B, fp16 execution, one warmup, and three timed
repetitions.

## Recorded result

| Variant | Whole-model storage | Calibration perplexity | Median forward | Forward throughput |
|---|---:|---:|---:|---:|
| Floating point | 2,200,099,584 B | 51.3205 | 65.1 ms | 15.37/s |
| Portable int8 weight-only | 1,232,792,320 B | 51.5024 | 93.5 ms | 10.70/s |
| CUDA int8 GEMM | 1,232,792,320 B | 51.5024 | 151.4 ms | 6.61/s |
| bitsandbytes int8 | 1,232,792,320 B | 46.3053 | 151.3 ms | 6.61/s |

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

bitsandbytes passed the layer-level parity test and ran on the RTX 3050, but
did not improve end-to-end latency. Its lower calibration perplexity in this
run is not automatically a quality win because the four-sentence set is too
small to support that conclusion.

## Batch-scaling result

The batch benchmark uses the same 128-token input for every row and measures a
full forward pass. It is a prefill proxy, not end-to-end streaming scheduler
throughput.

| Batch | fp16 aggregate tok/s | Portable int8 | Native int8 GEMM | bitsandbytes int8 |
|---:|---:|---:|---:|---:|
| 1 | 1,544 | 1,385 | 682 | 955 |
| 4 | 5,676 | 3,600 | 2,546 | 2,974 |
| 16 | 5,674 | 4,870 | 2,808 | 7,425 |

At batch 16, bitsandbytes was 30.9% faster in aggregate tokens/s than fp16
while using 44.0% less model storage. Its per-sequence throughput was still
lower because the aggregate gain comes from processing 16 sequences together.
The backend remains opt-in because it loses at batch 1 and 4, and scheduler
admission, KV-cache traffic, and streaming latency were not measured here.

The optimization gate keeps all quantized backends opt-in for
memory-constrained experiments. The CUDA backend is a correctness and
execution experiment, not the default. The next substantive optimization is
kernel fusion across activation quantization and the linear projection, or a
larger-batch serving benchmark where integer kernels can amortize launches.

## Limitations

- The calibration set contains four short hand-written sentences.
- The benchmark measures full forward passes, not end-to-end streaming with
  scheduler and KV-cache traffic.
- Float32 scales and floating-point non-linear layers make whole-model ratio
  lower than the ideal 4x int8 ratio.
- No claim is made that this reference path is faster than fp16.

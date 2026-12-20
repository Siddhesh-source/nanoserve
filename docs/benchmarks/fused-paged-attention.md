# Fused Paged Attention

## Question

Can a Triton kernel remove the intermediate compact-KV and SDPA staging costs
from one-step paged decode attention while preserving the reference output for
mixed-length and grouped-query batches?

## Implementation

`nanoserve/triton_attention.py` provides an opt-in Triton kernel selected with
`paged_decode_attention(..., use_triton=True)`. Each program handles one
query-head row, reads historical tokens directly from physical blocks, adds an
optional current token at its logical position, and performs online softmax.
The kernel does not create a compact K/V tensor or a full attention-score
matrix. The existing row-wise reference and vectorized SDPA paths remain
unchanged and remain the defaults.

## Verification status

| Evidence | Result | Classification |
|---|---|---|
| CPU import and explicit CUDA guard | Passed | Integration/operability |
| Reference paged-attention suite | 9 passed | Correctness |
| Black, flake8, mypy | Passed | Quality |
| CUDA Triton parity | Passed: mixed lengths, GQA, and current KV | Correctness |
| RTX 3050 batch 1/4/16/32 timing | Passed: three synchronized trials | Real-model-hardware tensor evidence |

The validation used the local NVIDIA GeForce RTX 3050 A Laptop GPU, CUDA 11.8,
PyTorch `2.7.1+cu118`, Python 3.10, and Triton `3.3.1` through the compatible
Windows Triton port. The project remains Linux-first for Triton deployment, so
the Windows-port result is evidence for CUDA semantics and this GPU, while a
Linux Triton confirmation remains a portability follow-up.

## RTX 3050 results

The benchmark used seed 42, sequence length 127, block size 16, eight heads,
head dimension 32, five warmups, and ten synchronized timed iterations. Values
below are medians across three complete benchmark runs. Units are milliseconds
per attention call.

| Batch | Row-wise paged | Vectorized SDPA | Triton fused | Compact dense | Triton reduction vs SDPA |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.509 | 0.649 | 0.272 | 0.870 | 58.2% |
| 4 | 1.784 | 0.679 | 0.286 | 0.349 | 57.9% |
| 16 | 6.815 | 0.652 | 0.274 | 0.296 | 57.9% |
| 32 | 14.048 | 0.641 | 0.287 | 0.621 | 55.3% |

These are attention tensor timings, not end-to-end model serving throughput.
The Triton kernel is faster than vectorized SDPA in this controlled workload at
all required batch sizes. The result supports promoting the kernel as an
opt-in implementation, not replacing the generic backend or claiming a whole
model speedup.

## Reproduction on a compatible CUDA lane

```bash
python -m pytest tests/test_paged_attention.py -q
python -m benchmarks.paged_attention --device cuda --output-dir results/fused-paged-attention
```

The benchmark uses seed 42, sequence length 127, block size 16, eight heads,
head dimension 32, five warmups, and ten synchronized repetitions at batch
sizes 1, 4, 16, and 32. Its CSV includes `triton_ms` alongside the row-wise,
vectorized SDPA, and compact dense timings. A promotion run must also compare
token parity and mixed-length rows on the same CUDA device.

## Interpretation and limitation

The implementation removed a known materialization boundary and now has real
CUDA parity plus measured advantage over vectorized SDPA on the RTX 3050.
It remains opt-in because this is a tensor-level kernel benchmark, not a full
model serving benchmark, and because the validation used the Windows Triton
port. The generic backend remains the default until an end-to-end model run
shows the same benefit without regressions.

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
| CUDA Triton parity | Not run | External hardware/runtime blocker |
| RTX 3050 batch 1/4/16/32 timing | Not run | External hardware/runtime blocker |

The local environment exposes the RTX 3050 driver, but its installed PyTorch
build reports CUDA unavailable and Windows cannot install the Linux-targeted
Triton wheel used by the project. No kernel speedup or CUDA correctness claim
is made from this environment.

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

The implementation removes a known materialization boundary, but code presence
is not performance evidence. The kernel remains opt-in until a Linux/CUDA run
shows numerical parity and a measured advantage over the vectorized SDPA path
for the target workload. If Triton is slower or numerically divergent, the
benchmark result must remain a no-go and the generic backend must stay the
default.

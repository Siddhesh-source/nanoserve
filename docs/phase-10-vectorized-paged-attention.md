# Phase 10: Vectorized Paged Attention

## Decision

NanoServe now has a vectorized SDPA staging path for paged decode attention.
The path is opt-in through `paged_decode_attention(..., use_sdpa=True)` and the
existing readable reference path remains the fallback. The generic Hugging
Face backend and default configuration were not changed.

## Root cause addressed

The earlier SDPA experiment still copied every sequence row in a Python loop
before dispatching to PyTorch SDPA. That left the main batching cost in Python.
The new path instead:

1. views each row's physical blocks as a token dimension once;
2. builds one variable-length validity mask on the device;
3. scatters each row's current K/V into its logical position in a batched
   operation; and
4. dispatches grouped-query attention to `scaled_dot_product_attention` once.

The current-token placement matters. Appending it after the maximum physical
capacity would be incorrect for mixed-length rows, so the implementation uses
each row's logical history length as the scatter index.

## Correctness gate

Command:

```text
python -m pytest tests/test_paged_attention.py -q
```

Result: **8 passed**.

Coverage includes dense equivalence, grouped-query heads, custom scale, empty
rows, partial blocks, invalid shapes, and current-token K/V with mixed lengths.

## Portable benchmark

Command:

```text
python -m benchmarks.paged_attention --device cpu --output-dir results/vectorized-phase
```

The benchmark uses seed 42, sequence length 127, block size 16, eight heads,
head dimension 32, five warmups, and ten timed iterations. These are tensor
operation measurements, not end-to-end serving latency.

| Batch | Row-wise paged (ms) | Vectorized SDPA (ms) | Compact dense (ms) | Vectorized improvement vs row-wise |
|---:|---:|---:|---:|---:|
| 1 | 0.1620 | 0.1653 | 0.0560 | -2.0% |
| 4 | 0.6187 | 0.1917 | 0.1315 | 69.0% |
| 16 | 2.7956 | 0.3257 | 0.2538 | 88.4% |
| 32 | 6.4541 | 0.7455 | 0.6074 | 88.5% |

## Interpretation

The optimization removed the dominant Python row loop at batch sizes 4, 16,
and 32. It does not yet beat compact attention on this CPU tensor benchmark,
and batch 1 is effectively unchanged. That is expected because compact
attention receives already-contiguous K/V tensors, while the paged path still
has masking and physical-block padding costs.

This is a useful optimization layer result, not a completed fused-kernel
promotion. GPU measurements are pending because the current execution
environment reports no CUDA device. The RTX 3050 benchmark must be rerun with
the same workload and synchronization before changing the default path.

## Remaining blocker and next experiment

The remaining performance ceiling is GPU kernel fusion: projection, block
addressing, masking, and attention should avoid intermediate materialization.
The next valid experiment is a Triton or CUDA implementation on a compatible
Linux/CUDA lane, compared against both the generic backend and this vectorized
fallback at concurrency 1, 4, 16, and 32. Until that evidence exists, the
generic backend remains the safe default and the Llama direct path remains
opt-in.

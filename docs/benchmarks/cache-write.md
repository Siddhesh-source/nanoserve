# Batched paged-KV write benchmark

## Question

Does writing the current token for all active sequences through one paged-cache
operation reduce the Python and device-dispatch work of scalar per-request
writes?

## Method

`benchmarks/cache_write.py` compares the existing scalar API with
`PagedKVCache.write_batch` for equal one-token writes at batch sizes 1, 4, 16,
and 32. Each sample creates fresh sequences and a fresh cache. The benchmark is
a CPU control only; the real promotion evidence is the synchronized TinyLlama
GPU matrix in `vllm-comparison.md`.

Reproduce with:

```powershell
python -m benchmarks.cache_write --batch-sizes 1,4,16,32 --repetitions 9
```

## Interpretation policy

The batched path is expected to help on CUDA because it reduces per-request
cache-write dispatches. A CPU regression does not reject the design by itself,
but a GPU end-to-end regression rejects promotion. Tensor equality and cache
cleanup are mandatory in both cases.

## Phase 21 local control result

The nine-sample median CPU control produced:

| Batch size | Scalar ms | Batched ms | Change |
|---:|---:|---:|---:|
| 1 | 0.0769 | 0.1462 | -90.1% |
| 4 | 0.3573 | 0.1406 | +60.6% |
| 16 | 1.1142 | 0.1681 | +84.9% |
| 32 | 1.4911 | 0.1446 | +90.3% |

The result supports the high-concurrency hypothesis but rejects a single-row
default replacement. Phase 21 GPU promotion depends on the real model matrix,
not this CPU control.

## Research-informed scope

The design was compared against the relevant serving literature:

- [PagedAttention](https://arxiv.org/abs/2309.06180) motivates fixed-size
  physical blocks and direct attention over a logical block table. NanoServe
  already owns this representation; the selected change writes directly into
  those pages instead of rebuilding a contiguous cache object.
- [FlashAttention-2](https://arxiv.org/abs/2307.08691) shows that work
  partitioning and reducing intermediate movement matter on the GPU. It
  supports batching the write boundary, but does not justify changing the
  model's exact K/V values.
- [FlashInfer](https://arxiv.org/abs/2501.01005) uses composable block-sparse
  formats and load-balanced schedules for dynamic serving. Its direct-format
  principle supports the batched page-write interface; a fused Triton/CUDA
  write kernel is the next gate only if Phase 21 still leaves write overhead
  dominant.

KV quantization, sparse attention, eviction, and host offload were not selected
for this gate. They address capacity or attention-read bandwidth, and several
were already measured as memory-only or slower in NanoServe. They also change
the exactness or workload contract. They remain separate research phases, not
substitutes for the measured write-path bottleneck.

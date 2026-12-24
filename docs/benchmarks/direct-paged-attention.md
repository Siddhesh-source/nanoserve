# Direct Paged Attention Benchmark

## Question

Does Phase 6 consume paged storage directly and avoid a batch-wide compact KV
tensor while producing the same result as dense attention?

## Workload and method

This tensor-level reference microbenchmark uses batch sizes 1, 4, 16, and 32;
sequence length 127; block size 16; eight heads; head dimension 32; seed 42;
five warmups; and ten timed iterations.

```bash
python -m benchmarks.paged_attention --device cuda --output-dir results
```

Run with `--device cpu` for a CPU baseline. Results go to
`results/paged_attention_reference.csv`.

## Interpretation

The benchmark is a representation and correctness gate, not an end-to-end
serving claim. The paged path lets independently growing sequences address
their own blocks without moving them into contiguous per-request past tensors.
The current row-wise reference implementation is intentionally readable, so a
slower `paged_ms` is expected and identifies work for a future fused kernel.

Correctness requires the attention operation to include both the paged
historical tokens and the current token's projected K/V. The integration suite
now checks two variable-length requests over three decode steps on CPU and the
RTX 3050; all generated tokens matched the Hugging Face full-prefix reference.

## Recorded result

Run on 2026-12-20 with Python 3.10, PyTorch `2.7.1+cu118`, CUDA 11.8,
NVIDIA GeForce RTX 3050 Laptop GPU (4,094 MiB), float32 tensors, seed 42,
five warmups, and ten timed iterations:

| Batch | Paged ms | Compact ms | Paged K/V bytes | Compact K/V bytes |
|---:|---:|---:|---:|---:|
| 1 | 0.2704 | 1.6315 | 262,144 | 260,096 |
| 4 | 0.8999 | 0.1578 | 1,048,576 | 1,040,384 |
| 16 | 3.5740 | 0.1505 | 4,194,304 | 4,161,536 |
| 32 | 7.0043 | 1.0721 | 8,388,608 | 8,323,072 |

The direct path is faster at batch 1 in this run, but slower at higher batch
sizes because the reference implementation loops over rows and performs block
gathers in Python. Physical block storage is about 0.8% larger here because
length 127 occupies the final partially filled block; that is expected padding,
not a leak. These numbers justify profiling and vectorizing the reference path,
not claiming an end-to-end serving speedup.

## Limitations

This excludes model projections, MLP cost, scheduler cost, HTTP overhead,
prefill, fused FlashAttention/Triton, allocator fragmentation, and peak process
memory. It measures the reference tensor operation only.

## Phase 24: direct model-path integration gate

The direct Llama backend now uses `PagedKVCache.write_batch` for current-token
KV materialization and exposes `use_direct_triton` so the existing online
softmax kernel can be selected without changing the generic path. The default
remains SDPA and the feature is opt-in.

Local TinyLlama RTX 3050 prefix smoke, one repetition, 32 prompt tokens:

| Path | Cold TTFT | Warm TTFT | Result |
|---|---:|---:|---|
| Generic HF | 226.47 ms | 193.05 ms | reference |
| Direct Llama + SDPA | 258.71 ms | 311.14 ms | no-go |
| Direct Llama + Triton | unavailable | unavailable | Triton not installed |

This is not a promotion of the direct path. The batched page-write change is
correctness-tested, but the direct SDPA path is slower in this smoke and the
fused kernel cannot be evaluated in the current Windows environment. A Linux
environment with the project's compatible Triton dependency is required for
the next direct-backend gate.

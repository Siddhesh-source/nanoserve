# Memory: Paged KV Cache

## Question

Does fixed-size block allocation use less reserved KV storage than a naive
contiguous cache that reserves the maximum length for every sequence?

## Workload and method

- Concurrency: 1, 4, 16, and 32 sequences
- Maximum sequence length: 2,048 tokens
- Block size: 16 tokens
- Dimensions: 24 layers, 16 KV heads, 64 head dimensions, fp16 K/V
- Seed: 42
- Command: `python benchmarks/memory.py --output-dir results`

The naive layout reserves `sequence_count × max_sequence_length` token slots.
The paged layout rounds each sampled variable-length sequence independently to
the next block. The benchmark calculates reserved storage analytically instead
of allocating a multi-gigabyte tensor just to confirm the formula.

## Recorded result

| Sequences | Naive memory | Paged memory | Reduction |
|---:|---:|---:|---:|
| 1 | 192.0 MiB | 18.0 MiB | 90.6% |
| 4 | 768.0 MiB | 445.5 MiB | 42.0% |
| 16 | 3,072.0 MiB | 1,716.0 MiB | 44.1% |
| 32 | 6,144.0 MiB | 3,310.5 MiB | 46.1% |

Chart: [`paged_kv_memory.png`](../../results/paged_kv_memory.png).

## Interpretation and limits

Paging removes waste caused by reserving every sequence at the global maximum
length. The reduction depends on the length distribution and block size. This
measures reserved storage, not live CUDA allocator fragmentation, latency, or
attention-kernel throughput.

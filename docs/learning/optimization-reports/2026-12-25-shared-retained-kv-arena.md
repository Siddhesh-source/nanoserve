# Optimization gate: shared retained-KV arena

## Target and baseline

The Phase 22 target was to reduce retained model-past compaction without losing
exact token behavior or cleanup safety. Its real baseline was TinyLlama 1.1B
on a Tesla T4, fp16, one warmup, three measured repetitions, synchronized
stage profiling, and concurrency 1/4/16/32. Phase 22 reached 64.3%/44.4%/44.6%/
41.6% of vLLM and was a no-go versus Phase 21 at high concurrency.

This local gate measures the isolated cache movement that Phase 22 left
expensive: 22 layers, two KV heads, 128 retained tokens, 64-wide heads, CPU,
two warmups, and ten repetitions. It is explicitly not an end-to-end serving
claim.

## Root cause

Append-only storage removed full-sequence concatenation but still called one
copy for every request and every layer. At concurrency 32 this is a dispatch
fan-out problem. It is distinct from model forward time and from authoritative
paged-cache writes, which Phase 21 already reduced to 35.35 ms at concurrency
32.

## Research basis and selected strategy

- PagedAttention ([Kwon et al.](https://arxiv.org/abs/2309.06180)) motivates
  fixed-size physical storage with logical request mappings.
- SGLang ([Zheng et al.](https://arxiv.org/abs/2312.07104)) motivates explicit
  cache ownership structures, but radix sharing is not needed for this blocker.
- FlashInfer ([Ye et al.](https://arxiv.org/abs/2501.01005)) motivates block-
  sparse/composable KV layouts and load-balanced movement for dynamic batches.
- FlashAttention-2 ([Dao](https://arxiv.org/abs/2307.08691)) reinforces that
  work partitioning and memory movement, not only arithmetic, determine GPU
  efficiency.

The selected strategy is a shared token-addressed arena with per-request
offset/length/capacity metadata and one `index_copy_` per layer for a decode
batch. The model-facing boundary remains contiguous legacy KV views. This is
the smallest change that attacks the measured fan-out while retaining current
correctness and fallback behavior.

## Implementation and tests

Implemented `_RetainedPastArena` and `_ArenaRetainedPast` in
`nanoserve/engine/backend.py`; added span release/merge, geometric growth,
batched append, and backend integration. Added lifecycle tests for multiple
requests, growth, free-span reuse, invalid capacities, invalid positions, and
release cleanup. Added `benchmarks/retained_kv_arena.py` and documented the
research and limitations in `docs/benchmarks/append-model-past.md`.

## Before/after local result

| Batch | Previous append (ms) | Arena append (ms) | Arena / previous |
|---:|---:|---:|---:|
| 1 | 1.02 | 2.21 | 0.46x |
| 4 | 3.16 | 4.38 | 0.72x |
| 16 | 18.36 | 12.71 | 1.45x |
| 32 | 23.97 | 15.26 | 1.57x |

The result confirms the expected high-concurrency crossover but also exposes a
low-concurrency regression. Full local verification is 258 passed, 7 skipped,
90.59% coverage, Black clean, and flake8 clean.

## Rejected alternatives

1. RadixAttention-style cross-request sharing: does not directly remove the
   per-layer append fan-out and introduces tenant/model namespace requirements.
2. A custom FlashInfer/FlashAttention kernel: larger scope and cannot be
   judged before the retained-state layout is stable.
3. Replacing the paged cache: would remove a tested reconstruction and
   eviction safety boundary.
4. One padded slab for all requests: wastes memory for heterogeneous lengths.

## Crossover follow-up

The first measurement exposed a low-batch regression, so the backend now
accepts `retained_arena_min_batch_size` (default 8). Small retained requests
remain on `_RetainedPast`; when a live decode batch reaches the threshold, its
states are migrated once into the shared arena. The promotion path is covered
by the multi-request test and does not change the authoritative paged cache.

The repeated local measurement was:

| Batch | Previous append (ms) | Arena append (ms) | Arena / previous |
|---:|---:|---:|---:|
| 1 | 1.27 | 2.23 | 0.57x |
| 4 | 4.09 | 4.71 | 0.87x |
| 16 | 13.78 | 13.04 | 1.06x |
| 32 | 36.88 | 25.17 | 1.47x |

The isolated crossover policy now matches the measured trade-off, but these
numbers remain CPU cache-movement evidence rather than serving evidence.

## Real RTX 3050 validation

The identical TinyLlama 1.1B workload was then run locally on an NVIDIA RTX
3050 Laptop GPU: fp16, 128 prompt tokens, 32 output tokens, one repetition,
concurrency 1/4/16/32, with cleanup assertions. The arena threshold was 8 for
the candidate and 1,000 for the per-request append control. Results were:

| Concurrency | Per-request append tok/s | Shared arena tok/s | Arena delta | Cleanup |
|---:|---:|---:|---:|---|
| 1 | 11.83 | 11.27 | -4.7% | pass |
| 4 | 31.74 | 28.02 | -11.7% | pass |
| 16 | 49.71 | 50.70 | +2.0% | pass |
| 32 | 58.30 | 58.45 | +0.3% | pass |

The arena does not produce a material end-to-end gain. Its isolated copy
advantage is masked by padding/gather/model execution and its one-time
migration cost. The default threshold is therefore restored to 10,000, making
the shared arena an explicit research option rather than an implicit serving
policy.

## Promotion decision and next experiment

**No-go for promotion; do not run Kaggle.** The candidate is correct and
cleanup-safe, but the real local result is flat at 16/32 and worse at 1/4.
The remaining blocker is the generic Hugging Face model-cache boundary, not
per-request append dispatch alone. A future promotion candidate must fuse
retained-cache movement with model execution or use a direct block-aware
attention/cache backend; another remote run of this arena would not be a
research-backed use of GPU time.

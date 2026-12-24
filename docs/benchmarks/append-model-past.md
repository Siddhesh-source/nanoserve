# Append-only retained model KV benchmark gate

## Scope

Phase 21 identified retained model-past compaction as the remaining dominant
stage: 268.01 ms at concurrency 32 after batched page writes. Phase 22 adds an
opt-in `--append-model-past` path. It preallocates each retained model KV mirror
for the admitted prompt plus maximum output, then appends only the new token's
K/V tensors during decode.

The paged KV cache remains authoritative. If the retained mirror is evicted,
the backend reconstructs it from the paged cache. The scheduler treats
preallocated capacity as a worst-case reservation even when incremental
retained-KV admission is selected, preventing the optimization from exceeding
the configured memory budget.

## Promotion gate

- Exact token parity with the non-append path.
- Memory accounting includes unused preallocated capacity.
- Eviction and resumption reconstruct correctly.
- Cancellation and completion release all model and paged-cache state.
- The real TinyLlama/T4 1/4/16/32 matrix improves integrated throughput and
  remains cleanup-safe.

The GPU run is the promotion evidence. The opt-in path is not a default until
the gate passes.

## Research-led Phase 23 candidate: shared retained-KV arena

The Phase 22 result shows that eliminating full-sequence concatenation was not
enough: the remaining work was still dispatched once per request and layer.
The next candidate is based on three primary designs:

1. [PagedAttention (Kwon et al., SOSP 2023)](https://arxiv.org/abs/2309.06180)
   uses fixed-size blocks and logical-to-physical mappings to avoid fragmented,
   independently growing KV allocations.
2. [SGLang (Zheng et al., 2023)](https://arxiv.org/abs/2312.07104) uses a radix
   structure for reusable KV ownership. NanoServe does not adopt radix reuse in
   this phase because cross-request sharing is a separate correctness and
   tenancy boundary.
3. [FlashInfer (Ye et al., MLSys 2025)](https://arxiv.org/abs/2501.01005)
   describes block-sparse/composable KV formats and load-balanced scheduling
   for dynamic serving. The directly applicable part here is batched movement
   over logical spans; its custom CUDA attention engine is outside this patch.

The implementation adds a shared token-addressed arena in
`nanoserve/engine/backend.py`. Each request receives an offset, length, and
capacity. The Hugging Face boundary still receives contiguous per-request
views, so exact token semantics and the existing fallback remain unchanged.
For a decode batch, current-token K/V is appended with one indexed write per
layer rather than one copy per request and layer. Released spans return to a
merged free list.

### Local evidence

`python -m benchmarks.retained_kv_arena --batch-sizes 1 4 16 32 --repetitions 10`
was run on the development CPU with 22 layers, two KV heads, 128 retained
tokens, and 64-dimensional heads. It is a cache-movement microbenchmark, not
an end-to-end serving claim:

| Batch | Previous per-request append | Shared arena append | Relative speed | Decision |
|---:|---:|---:|---:|---|
| 1 | 1.27 ms | 2.23 ms | 0.57x | keep old path |
| 4 | 4.09 ms | 4.71 ms | 0.87x | keep old path |
| 16 | 13.78 ms | 13.04 ms | 1.06x | exploratory only |
| 32 | 36.88 ms | 25.17 ms | 1.47x | exploratory only |

The batch-1/4 regression is expected indexing overhead and prevents making the
arena unconditional. `retained_arena_min_batch_size` can keep batch 1/4 on the
per-request path and promote a live batch into the arena for experiments. The
controlled local TinyLlama comparison did not show an end-to-end improvement
over per-request append: arena/per-request throughput was 11.27/11.83,
28.02/31.74, 50.70/49.71, and 58.45/58.30 tok/s at concurrency 1/4/16/32.
All cleanup checks passed, but the high-concurrency gains were not material
enough to promote. The default threshold is therefore conservative (10,000),
leaving the arena opt-in.

### Rejected alternatives

- RadixAttention-style cross-request sharing: valuable for repeated prompts,
  but it does not address the measured per-layer append fan-out and would add a
  tenant/model identity requirement.
- A custom FlashAttention/FlashInfer kernel: likely valuable after the cache
  representation is stable, but too broad to use as a first response to a
  Python-side retained-state bottleneck.
- Replacing the authoritative paged cache: rejected because it would weaken
  eviction/reconstruction safety and duplicate an already-tested ownership
  layer.
- Always using a single padded batch slab: rejected because it wastes memory
  under heterogeneous sequence lengths and undermines the paged-memory goal.

### Promotion decision

The arena reduces isolated copy fan-out but does not materially improve this
real serving workload. It remains a research option for a future fused model
cache path; the production default stays with per-request append. No Kaggle run
is justified because the local promotion hypothesis was not supported.

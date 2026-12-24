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

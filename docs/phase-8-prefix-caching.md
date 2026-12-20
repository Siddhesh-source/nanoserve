# Phase 8: Prefix KV caching

## Decision

NanoServe now reuses complete, token-identical KV-cache blocks across requests.
The cache owns a prefix index keyed by the exact prompt token tuple. Admission
selects the longest matching complete-block prefix, shares those physical
blocks, and allocates private capacity for the remaining prompt and generated
tokens.

## Implementation

- `nanoserve/cache.py` owns prefix indexing, reference counts, prefix matching,
  and copy-on-write block isolation.
- `nanoserve/engine/scheduler.py` starts prefill at the matched prefix length
  and registers complete prompt blocks after successful prefill.
- `tests/test_cache.py` covers reuse, longest-match behavior, ownership
  clearing, and copy-on-write.
- `tests/test_engine.py` verifies that cached prompt tokens are not sent to the
  backend again.
- `benchmarks/prefix_cache.py` measures scheduler-level prompt work at 1, 4,
  16, and 32 concurrent sequences.

## Correctness boundary

Only complete blocks are indexed. A request with a partial final block gets no
partial reuse. Prefix blocks are reference-counted by both live sequences and
the prefix index. If a live sequence writes to a shared block, the cache copies
the block before mutation, preserving the other sequence and the reusable
prefix. `clear_prefix_cache()` releases index ownership without invalidating
live sequences.

## Capacity and operations

Prefix entries currently remain resident until `clear_prefix_cache()` is called;
there is no automatic LRU eviction in this phase. This is deliberate so the
correctness boundary is explicit. Production deployment should add a bounded
eviction policy and expose hit/miss counters before enabling unrestricted
prefix admission.

## Evidence

The policy benchmark is documented in
[`docs/benchmarks/prefix-cache.md`](benchmarks/prefix-cache.md). It proves
prompt-token work reduction in the scheduler/cache path, not end-to-end GPU
latency. A real-model TTFT comparison is the follow-up validation before
claiming serving-level speedup.

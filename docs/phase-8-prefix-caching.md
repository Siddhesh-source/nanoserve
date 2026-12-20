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

Prefix entries are now bounded by the physical block pool. When an allocation
needs space, the cache evicts least-recently-used reusable entries first. A
live sequence keeps its reference, so eviction removes reuse eligibility but
cannot invalidate active KV state. `clear_prefix_cache()` remains available for
an explicit flush.

The cache also records lookups, hits, misses, reused tokens, hit rate, and
evictions. These metrics separate a cache-policy problem from a model-launch or
decode-latency problem.

## Optimization layer and research decisions

The optimization pass was triggered because the first implementation had linear
entry scans, permanent prefix residency, limited cumulative reuse, and no hit
telemetry. The changes follow the design direction of mature systems:

- vLLM's automatic prefix caching identifies blocks by the block contents and
  preceding prefix and keeps a hash-to-block mapping. NanoServe keeps an exact
  token-tuple key for collision-free correctness, but performs block-step map
  lookup instead of scanning every entry. See the [vLLM automatic prefix
  caching design](https://docs.vllm.ai/en/latest/design/prefix_caching/).
- SGLang's RadixAttention uses a prefix tree and cache-aware eviction. NanoServe
  uses the simpler exact block map at this phase; a radix tree becomes valuable
  when prompt diversity makes the entry count large enough to justify its
  mutation and eviction complexity. See the [SGLang RadixAttention
  overview](https://www.lmsys.org/blog/2024-01-17-sglang/).
- CacheBlend shows that reusing non-prefix chunks requires selective KV
  recomputation because later chunks depend on earlier context. NanoServe does
  not pretend that arbitrary chunk reuse is equivalent to prefix reuse. It is a
  separate correctness-gated phase. See the [CacheBlend
  paper](https://arxiv.org/abs/2405.16444).

## Remaining blockers

- The current cache is process-local and GPU-resident. It has no SSD/CPU tier,
  persistence, or cross-worker transfer protocol.
- Eviction is now reuse-aware: entries are ranked by cumulative hit count times
  recomputation length, with recency as the tie-breaker. This keeps frequently
  reused expensive prefixes longer than cold entries. Tenant policy is still a
  future layer.
- Prefix identity is exact token identity within one cache instance. A shared
  multi-tenant service needs an explicit tenant/model/dtype namespace and
  authorization policy before sharing cached blocks across users.
- TinyLlama 1.1B weights are now locally complete and SHA-256 verified. The
  three-trial RTX 3050 result at 128 prompt tokens and 120 cached tokens is
  documented below and meets the ≥50% TTFT target.

## Evidence

The policy benchmark is documented in
[`docs/benchmarks/prefix-cache.md`](benchmarks/prefix-cache.md). It proves
prompt-token work reduction in the scheduler/cache path, not end-to-end GPU
latency. A real-model TTFT comparison is the follow-up validation before
claiming serving-level speedup.

The real TinyLlama benchmark now reports:

| Trial | Cold TTFT | Warm TTFT | Reduction |
|---:|---:|---:|---:|
| 1 | 201.60 ms | 90.72 ms | 55.0% |
| 2 | 195.43 ms | 88.47 ms | 54.7% |
| 3 | 199.52 ms | 84.99 ms | 57.4% |

Workload: TinyLlama 1.1B, RTX 3050 CUDA, fp16, 128 prompt tokens, 120 cached
tokens, 8 suffix tokens, one generated token, one CUDA warmup before timing.
This meets the phase target for the stated workload. Shorter 32-token prompts
still benefit less because generic Hugging Face past reconstruction and decode
launch overhead dominate; that limitation remains documented rather than
hidden.

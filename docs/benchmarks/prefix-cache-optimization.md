# Prefix-cache optimization benchmark

## Question

Does the optimization layer improve the cache's engineering behavior without
weakening exact reuse or live-sequence safety?

## Changes measured

The optimization layer replaces entry-by-entry prefix scans with complete-block
map lookups, registers every cumulative complete prefix, adds LRU eviction under
pressure, and exposes hit/miss/reuse/eviction metrics.

## Evidence

The regression suite covers:

- longest exact prefix selection and block-step matching;
- cumulative registration of every complete prefix;
- LRU eviction when reusable entries exhaust the block pool;
- eviction and explicit flush while live sequences still own shared blocks;
- copy-on-write isolation after a shared-prefix write;
- scheduler omission of cached prompt tokens.

Run it with:

```bash
python -m pytest tests/test_cache.py tests/test_engine.py -q
python -m benchmarks.prefix_cache --output-dir results
python -m benchmarks.prefix_cache_optimization --output-dir results
```

The lookup benchmark compares the former linear scan with the optimized
complete-block map at 64, 256, and 1,024 entries. It reports Python-level
lookup time and is not a model TTFT benchmark.

### Recorded local result

Environment: Python 3.11, CPU policy benchmark, 100 repetitions, median
microseconds per lookup.

| Prefix entries | Linear scan | Block-step map | Relative speedup |
|---:|---:|---:|---:|
| 64 | 9.90 µs | 0.70 µs | 14.14× |
| 256 | 40.70 µs | 0.70 µs | 58.14× |
| 1,024 | 150.40 µs | 0.70 µs | 214.86× |

These numbers demonstrate lookup scaling for this Python reference workload.
They do not predict GPU TTFT because model execution, CUDA launch overhead,
and cache memory traffic are absent.

The policy benchmark still reports 75% prompt-token work reduction for a
12-token shared prefix in a 16-token prompt at 1, 4, 16, and 32 concurrent
requests. This is a scheduler/cache result, not an end-to-end TTFT claim.

## Interpretation and limits

The optimization improves reuse coverage and prevents permanent cache
starvation, but the current repository does not yet contain a before/after
microbenchmark of Python lookup wall time under millions of entries. The
measured acceptance boundary is therefore correctness, capacity behavior, and
telemetry; a large-cardinality lookup benchmark is the next measurement before
claiming a numeric lookup speedup.

Non-prefix reuse remains intentionally excluded. CacheBlend reports that
arbitrary reused chunks require selective recomputation to preserve the
cross-attention relationship with preceding context. Reusing those blocks
directly would produce a faster but semantically different engine.

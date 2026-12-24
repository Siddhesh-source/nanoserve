# Optimization gate: Phase 20 stage-attribution result

The synchronized GPU gate completed. NanoServe/vLLM ratios were 61.8%, 40.7%,
36.6%, and 32.0% at concurrency 1, 4, 16, and 32. The 50% high-concurrency
target remains open.

Cache writes measured 25.04, 100.04, 405.62, and 814.47 ms. Decode forward
measured 187.29, 230.22, 228.42, and 232.56 ms. This scaling pattern makes
cache compaction and paged-KV writes the next optimization target.

The next implementation must optimize `_compact_past` and `_write_new_kv`, pass
local tensor-equivalence and lifecycle tests, and rerun the same Kaggle matrix.
No default behavior changes and no target-achieved claim are made yet.

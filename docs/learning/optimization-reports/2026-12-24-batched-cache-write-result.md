# Optimization gate: Phase 21 GPU result

The batched page-write gate is accepted as an internal high-concurrency
optimization. NanoServe/vLLM ratios were 61.5%, 43.6%, 48.2%, and 49.6% at
concurrency 1/4/16/32. Cache-write time at concurrency 32 fell from 814.47 ms
to 35.35 ms, while cache compaction measured 268.01 ms.

The next gate is append-only retained model-past storage or direct integration
with the Transformers cache object. It must include token parity, retained
memory accounting, eviction/resumption, cancellation cleanup, and the same T4
matrix. A fused write kernel is no longer the first priority because the write
stage is no longer dominant.

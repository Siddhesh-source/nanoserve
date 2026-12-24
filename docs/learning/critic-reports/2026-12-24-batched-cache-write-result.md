# Critic report: Phase 21 GPU result

The real Kaggle T4 matrix completed with cleanup passing in every row. NanoServe
reached 61.5%, 43.6%, 48.2%, and 49.6% of vLLM at concurrency 1, 4, 16, and
32. The target remains open because all high-concurrency rows are below 50%.

The cache-write stage fell from 814.47 ms at concurrency 32 in Phase 20 to
35.35 ms in Phase 21. Retained model-past compaction is now the dominant
remaining measured cost at 268.01 ms. The next investigation boundary is
append-only retained-past storage or direct model-cache integration, with
memory-pressure and exactness tests.

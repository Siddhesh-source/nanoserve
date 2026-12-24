# Critic report: Phase 22 append-only GPU result

The real Kaggle T4 run completed with cleanup passing in every row. NanoServe
reached 64.3%, 44.4%, 44.6%, and 41.6% of vLLM at concurrency 1, 4, 16, and
32. This is below the Phase 21 result, including 41.6% versus 49.6% at
concurrency 32.

The page-write stage remained low, but the compaction-stage measurement was
still 225.92 ms at concurrency 32. Per-request preallocated buffers did not
remove enough dispatch and copy overhead from the integrated path. Memory
capacity also becomes a trade-off because each request reserves maximum
retained KV capacity.

The implementation is correct and lifecycle-safe, but the performance gate is
a no-go. It must not become the default backend policy.

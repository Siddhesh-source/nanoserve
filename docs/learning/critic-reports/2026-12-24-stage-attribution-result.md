# Critic report: Phase 20 stage-attribution result

The real Kaggle T4 run completed with TinyLlama 1.1B, one warmup, three
repetitions, retained model past, and the 1/4/16/32 matrix. NanoServe reached
61.8%, 40.7%, 36.6%, and 32.0% of vLLM. Cleanup passed in every measured cell.

At concurrency 32, cache writes took 814.47 ms, compared with 232.56 ms for
decode forward, 471.75 ms for prefill, and 59.60 ms for reconstruction. Cache
writes are the largest measured backend stage where the target is missed most.

The synchronized profiler adds diagnostic overhead and accumulates stage time
over the batch, so the values are not a claim of avoidable time. They do set the
next code boundary: inspect `_compact_past`, `_write_new_kv`, tensor copies, and
per-request writes while preserving authoritative paged-cache ownership.

Decision: reject further decode-mask tuning as the immediate action and promote
cache write/compaction to the next optimization phase.

# Critic report: Phase 21 batched cache writes

## Scope review

Phase 20 showed cache-write timing growing to 814.47 ms at concurrency 32. The
implementation adds `PagedKVCache.write_batch` and changes generic decode to
collect the current-token K/V for the active batch and issue one indexed write
per layer. Retained model-past compaction remains separate and is measured as
`cache_compaction` when enabled.

## Research fit

PagedAttention supports fixed block ownership and direct page access. FlashInfer
supports composable block formats for dynamic serving. FlashAttention-2 supports
the broader conclusion that work partitioning and intermediate movement matter.
The selected change applies those principles without introducing lossy cache
values, sparse attention, or a second cache authority.

## Risks

- Batch size 1 is slower in the CPU control, so the implementation must not be
  treated as a universal latency optimization.
- Indexed writes and copy-on-write must preserve shared-prefix isolation.
- Profiling must distinguish cache compaction from the actual page write.
- GPU dispatch behavior may differ from CPU results.

## Local evidence

The full suite passed with 255 tests, 7 skips, and 90.49% coverage. Black and
flake8 passed. The CPU microbenchmark improved batched write time by 60.6%,
84.9%, and 90.3% at batch sizes 4, 16, and 32, while batch 1 regressed.

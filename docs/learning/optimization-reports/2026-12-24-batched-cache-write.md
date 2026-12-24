# Optimization gate: Phase 21 batched cache writes

## Goal

Move NanoServe toward at least 50% of vLLM throughput at concurrency 4, 16,
and 32 while retaining token correctness, cleanup, and paged-cache ownership.

## Gate

1. Local tensor-equivalence and copy-on-write tests pass.
2. Local Black, flake8, full pytest, and 90% coverage pass.
3. CPU control shows the intended high-concurrency direction without hiding a
   batch-1 regression.
4. Kaggle repeats the identical TinyLlama/T4 1/4/16/32 matrix with stage
   attribution and cleanup checks.
5. Promote only if integrated GPU throughput improves without a correctness or
   lifecycle regression. Otherwise keep the API as an internal primitive and
   advance to the fused write/compaction gate.

## Remaining phase map

- Phase 21: batched indexed writes, current implementation.
- Phase 22: fused Triton/CUDA page-write and compaction kernel, only if the
  Phase 21 trace still identifies write or compaction as dominant.
- Phase 23: append-only retained model-past storage or direct model-cache
  integration, only if compaction remains dominant after Phase 22. This phase
  needs explicit memory-capacity and eviction tests.
- Final blocker review: if the exact generic Hugging Face backend remains below
  50% after these gates, document the backend boundary as the blocker and stop
  changing the target definition. A custom fused model/cache backend or a
  different model-runtime comparison becomes a separate project goal.

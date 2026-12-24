# Optimization gate: Phase 22 append-only retained model past

## Decision

Reject append-only retained model past as a throughput promotion. The same
real-model T4 matrix produced 44.4%, 44.6%, and 41.6% of vLLM at concurrency
4/16/32, compared with 43.6%, 48.2%, and 49.6% for Phase 21 batched writes.

## What was learned

Reducing logical full-past copying is not sufficient when the replacement still
performs many per-request, per-layer device copies. The measured bottleneck is
now the lack of a shared batched retained-state update, not scalar writes into
the authoritative paged cache.

## Gate closure

The loop tested vectorized decode setup, retained model-past reuse, batched
paged writes, and append-only retained buffers. The first two did not meet the
target; batched writes were promoted internally and reached 49.6% at
concurrency 32; append-only buffers were rejected. No further Kaggle run is
authorized until a new local design provides stronger evidence under Rule 19.

The remaining blocker is the generic Hugging Face backend's per-request cache
representation. Closing it requires a shared batched retained-state arena or a
direct model-cache backend, both with a local memory and correctness gate.

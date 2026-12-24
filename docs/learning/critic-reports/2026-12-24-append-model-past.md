# Critic report: Phase 22 append-only retained model past

Phase 21 showed that batched page writes reduced the concurrency-32 write stage
from 814.47 ms to 35.35 ms, exposing retained-past compaction at 268.01 ms.

Phase 22 adds `_RetainedPast`, a preallocated per-request KV buffer. Existing
past state is copied once into the buffer; later decode steps copy only the new
token into the next slot. The paged KV cache remains authoritative and mirror
eviction remains supported.

The scheduler recognizes preallocation and reserves the full prompt-plus-output
model KV estimate, including when incremental policy is requested. This avoids
the safety bug where logical reservations could be smaller than physical
preallocated memory.

Local evidence: 256 tests passed, 7 skipped, 90.47% coverage, Black passed, and
flake8 passed. GPU promotion remains pending.

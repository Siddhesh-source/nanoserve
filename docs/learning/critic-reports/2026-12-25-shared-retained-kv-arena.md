# Critic report: shared retained-KV arena

## Scope and baseline

Reviewed the Phase 23 diff from the current working baseline after the Phase
22 append-only result. The change adds a shared token-addressed arena to
`nanoserve/engine/backend.py`, a cache-movement benchmark, lifecycle tests, and
research-backed benchmark documentation. The Phase 22 GPU baseline is the
TinyLlama/Tesla T4 1/4/16/32 matrix, where append-only model past reached
41.6% of vLLM at concurrency 32 and remained below Phase 21.

## Lifecycle review

- Admission: existing scheduler reservations remain authoritative; the arena
  does not silently bypass retained-KV budget checks.
- Prefill: each retained request receives a span and its legacy K/V is copied
  into the arena. Hugging Face still sees the same per-request tensor shape.
- Decode: active request views are padded as before. Current-token updates are
  collected and written with one indexed operation per layer.
- Release and eviction: request spans return to a merged free list. The
  authoritative paged cache remains available for reconstruction.
- Failure and capacity: invalid capacities and non-contiguous appends fail
  closed; arena growth copies existing allocations before replacing the layer
  buffers.
- Isolation: spans are request-local. No cross-request prefix sharing or
  tenant identity change was introduced.

## Findings

### Medium: low-concurrency overhead remains

The CPU microbenchmark shows arena/previous append speed ratios of 0.57x at
batch 1 and 0.87x at batch 4. This is a performance trade-off, not a
correctness blocker. The new `retained_arena_min_batch_size=8` policy keeps
these widths on the old path; real workload validation is still required.

### Medium: GPU and end-to-end behavior are unverified

The local RTX 3050 validation now exists, with real TinyLlama throughput and
cleanup evidence. It shows no material arena gain over the per-request append
control: -4.7%/-11.7%/+2.0%/+0.3% at concurrency 1/4/16/32. This closes the
promotion question as a no-go for this candidate; it does not prove a custom
fused cache backend cannot improve the boundary later.

### Low: geometric arena growth can temporarily duplicate memory

Growth allocates new layer buffers and copies the old arena before Python
releases the old tensors. This is safe but can cause a temporary peak. The
scheduler's retained-KV reservation remains conservative, but the next GPU
gate must measure allocator peaks and growth frequency.

## Verification

- Focused arena and append tests: 3 passed.
- Full suite: 258 passed, 7 skipped.
- Coverage: 90.59%, meeting the project threshold.
- Black: passed with line length 100.
- flake8: passed.
- Diff whitespace check: passed.
- Real RTX 3050 TinyLlama capacity run: all 8 cells cleanup-safe.

## Decision

**PASS WITH OPEN FOLLOW-UP.** No correctness, lifecycle, security, or data-loss
blocker was found. The candidate is no-go for performance promotion, the safe
per-request default is restored, and a remote GPU run is not justified.

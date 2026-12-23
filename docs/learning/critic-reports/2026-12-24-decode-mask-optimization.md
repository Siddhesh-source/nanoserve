# Critic report: vectorized decode mask construction

## Scope and baseline

- Issue: #79
- Baseline: `a1e4bb9` after trusted namespace hardening.
- Goal: reduce Python control overhead when constructing generic decode masks
  at high concurrency without changing model inputs.
- Changed paths: `nanoserve/engine/backend.py`, `benchmarks/decode_mask.py`,
  `docs/benchmarks/decode-mask.md`, `docs/BENCHMARKS.md`, and engine tests.

## Review

The new path creates a length tensor and an arange tensor on the model device,
constructs the prefix mask through broadcasting, forces the current-token
column on, and derives `position_ids` from the same lengths. It preserves the
old mask semantics for variable sequence lengths and avoids a Python row loop.
The change is isolated to generic decode; direct attention and prefill are
unchanged.

## Findings

### Blockers

None found. No cache ownership, lifecycle, sampling, or authorization behavior
changed.

### Follow-ups

- Batch-one setup is slower in the CPU microbenchmark. The absolute cost is
  small, but a CUDA end-to-end check must confirm this does not regress
  single-request latency.
- The benchmark is a control-overhead microbenchmark, not a serving-throughput
  result. It cannot close the vLLM comparison gap by itself.

## Verification

- Black: pass.
- flake8: pass.
- Focused engine suite: 41 passed.
- Exact mask/position equality is asserted by the benchmark.
- Microbenchmark: 49.9%, 86.5%, and 92.7% faster at batch 4/16/32; 85.6%
  slower at batch 1.

## Decision

**PASS WITH OPEN FOLLOW-UP.** The narrow optimization is correct and useful for
batched decode control overhead. Keep the global vLLM target open until the
same CUDA serving matrix is rerun.

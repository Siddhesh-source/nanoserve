# Critic Gate: Workload-Aware Adaptive Prefill Threshold

## Scope and baseline

- Feature: Issue #47, configurable adaptive short-request threshold.
- Baseline: master at `89027bc` with adaptive default threshold equal to chunk size.
- Reviewed: scheduler constructor validation, adaptive allocation, cache writes,
  request phase transitions, cancellation/failure paths, synthetic benchmark,
  TinyLlama benchmark, tests, and documentation.

## Findings

### Correctness and capacity — no blocker

The threshold is validated as positive when provided and defaults compatibly to
`prefill_chunk_size`. Allocation remains bounded by the existing prefill budget,
uses the existing paged-cache append path, and does not alter cancellation or
failure cleanup. The regression test proves a medium prompt remains on the
long-prompt path when it exceeds the configured threshold.

### Performance — measured trade-off, not hidden

TinyLlama evidence shows threshold 4 preserves aggregate throughput but does not
isolate the 8-token request; thresholds 8 and 16 isolate it and reduce short
TTFT by about 80%, while increasing aggregate p95 TTFT. The policy remains
configurable and opt-in, with no unsupported promotion claim.

### Benchmark and documentation — no blocker

The synthetic and real-model harnesses record the threshold label. The public
benchmark page, benchmark index, local context, and optimization ledger record
hardware, model, dtype, repetitions, metrics, interpretation, and limitations.

## Verification

- Black: pass.
- flake8: pass.
- Focused scheduler and gate tests: 24 passed.
- Full Python 3.11 suite before final commit: 181 passed, 5 skipped.
- Python 3.10 scheduler tests: 22 passed.
- TinyLlama RTX 3050 matrix completed with 2,213.96 MiB allocated GPU memory.
- Mypy: only existing missing Triton stubs and untyped Transformers warnings/errors remain.

## Decision

**PASS WITH OPEN FOLLOW-UP.** The feature is correct and documented. Adaptive
threshold selection is not globally promoted because no tested threshold
dominates insertion on both aggregate and short-request objectives. The next
experiment is live queue/SLO-based threshold selection under 1/4/16/32 mixed
concurrency.

# Phase 3: Continuous Batching Scope

## Goal

Schedule variable-length requests in a shared decode batch so a completed
sequence releases its slot without making unrelated requests wait for the
slowest sequence in a static batch.

## Design

`ContinuousBatchScheduler` owns three lifecycle collections:

```text
waiting queue -> running batch -> completed store
       ^              |
       |              +-- EOS or max_new_tokens: retire sequence
       +----------------- refill available slot on the next step
```

The scheduler is model-agnostic. A `BatchStep` callback receives immutable
`SequenceSnapshot` values and returns one integer token per request ID. This
keeps admission and lifecycle behavior testable before model-attention and API
integration are implemented.

## Acceptance criteria

1. Waiting requests are admitted in FIFO order up to `max_batch_size`.
2. EOS and `max_new_tokens` retire only the matching sequence.
3. Waiting requests refill slots after completions without resetting unrelated
   sequence state.
4. Callback failures restore newly admitted requests and do not emit partial
   scheduler state.
5. The throughput benchmark produces rows and a chart for 1, 4, 16, and 32
   concurrent requests.

## Out of scope

- Model-attention integration or logits computation.
- HTTP/OpenAI API integration.
- Paged-cache allocation changes, prefix caching, or preemption.
- GPU kernel performance claims.

## Verification

Run locally:

```bash
python -m black --check nanoserve tests benchmarks examples
python -m flake8 nanoserve tests benchmarks examples
python -m pytest tests/ -q
python -m benchmarks.throughput --output-dir results
```

The recorded run produced continuous/static speedups of `1.14x`, `1.62x`, and
`1.50x` at 4, 16, and 32 concurrent requests. The 1-request point was `0.96x`,
which is expected parity because there is no completed slot to refill. These
are synthetic scheduler-policy measurements; real model throughput is tracked
separately by the integrated GPU smoke and future TinyLlama benchmark.

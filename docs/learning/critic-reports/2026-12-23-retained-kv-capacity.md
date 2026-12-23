# Critic report: retained model KV capacity gate

## Scope

Reviewed `benchmarks/retained_kv_capacity.py`, backend byte instrumentation,
the new regression test, benchmark documentation, and the RTX 3050 matrix.

## Findings

- The benchmark uses the real TinyLlama tokenizer and model on CUDA, with the
  same prompt length, output limit, concurrency, warmup, repetitions, and
  synchronization for both modes.
- `HuggingFaceBackend.retained_model_past_bytes` reports actual tensor bytes,
  not an estimate based on model configuration.
- The benchmark clears the prefix cache before checking cleanup, so prefix
  ownership does not create a false leak.
- All 24 measured cases across three repetitions per mode/cell reported
  cleanup success.
- No admission failures were measured because the benchmark intentionally
  provisions enough paged blocks. That is correct for isolating the mirror
  cost, but it is not a capacity-limit test.

## Open concerns

| Severity | Concern | Decision |
|---|---|---|
| Medium | Retained model KV grows linearly with active requests and context. | Keep the optimization opt-in and document the measured bytes. |
| Medium | The benchmark does not force cache exhaustion. | Add a future admission-pressure sweep with fixed device budget. |
| Medium | vLLM allocator memory is still unavailable through Torch counters. | Keep it explicitly unmeasured; do not infer a comparison. |

## Verification

- Focused engine tests: 33 passed.
- RTX 3050 capacity matrix: 1 warmup, 3 repetitions, 8 cells, all cleanup
  checks passed.
- Changed Python files pass Black at line length 100 and flake8.

## Verdict

**PASS WITH OPEN FOLLOW-UP.** The duplicate-KV capacity cost is measured and
documented. The retained path remains a safe opt-in optimization, not a
default, until admission-pressure and longer-context limits are measured.

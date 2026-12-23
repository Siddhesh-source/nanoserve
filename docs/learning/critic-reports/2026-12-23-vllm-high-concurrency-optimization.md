# Critic report: retained model KV optimization

## Scope

Reviewed the opt-in `reuse_model_past` implementation in
`nanoserve/engine/backend.py`, its lifecycle integration, benchmark flag and
metadata in `benchmarks/compare_vllm.py`, tests, local CUDA smoke, and the
controlled Kaggle comparison.

## Baseline and lifecycle review

The baseline reconstructed model past from authoritative paged storage on each
generic decode step. The new path retains a per-request legacy model-past
mirror, slices it for first-token correction, updates it after each forward,
and removes it from `release()`. Paged KV writes remain authoritative; the
mirror is an explicitly opt-in acceleration cache and is not used by default.

## Findings

| Severity | Finding | Evidence | Action |
|---|---|---|---|
| Medium | The mirror duplicates KV storage and can increase memory for longer prompts or many live requests. | The T4 matrix did not show a material peak change for this short workload, but it is not a capacity proof. | Keep opt-in; add longer-context and capacity-pressure benchmarks. |
| Medium | vLLM allocator memory remains unmeasured by Torch's counter. | vLLM reports 0 MB in the controlled run. | Preserve the field as invalid and keep allocator-aware instrumentation open. |
| Low | The local 3.11 interpreter is CPU-only. | The first GPU smoke failed before model execution; Python 3.10 has CUDA Torch and passed. | Document interpreter selection; do not treat the 3.11 failure as a code failure. |
| Informational | The opt-in path is generic-backend-specific. | Direct GPT-NeoX/Llama paths return before retained-past logic. | Benchmark direct paths separately before extending it. |

## Verification

- Focused tests: 37 passed.
- Full suite: 229 passed, 8 skipped.
- Coverage: 90.14%.
- Changed files: Black and flake8 passed.
- Local RTX 3050 TinyLlama smoke: completed 4 generated tokens; paged blocks
  and logical tokens both returned to zero.
- Kaggle T4: one warmup and three repetitions at concurrency 1/4/16/32;
  optimized and vLLM backends completed successfully.

## Verdict

**PASS WITH OPEN FOLLOW-UP.** The implementation is correct and materially
improves measured real-model throughput, but remains opt-in until longer-
context capacity behavior and allocator-aware memory measurement are resolved.

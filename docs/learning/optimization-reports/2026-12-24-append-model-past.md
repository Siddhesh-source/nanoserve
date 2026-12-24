# Optimization gate: Phase 22 append-only retained model past

## Objective

Remove repeated full-past `torch.cat` compaction from the retained model-past
decode path while preserving exact tokens, cache ownership, admission safety,
and lifecycle cleanup.

## Implementation

`HuggingFaceBackend(append_model_past=True)` preallocates a retained KV buffer
for the prompt plus remaining output tokens and appends current-token K/V in
place. The default remains unchanged. `compare_vllm.py` and the Kaggle runner
expose the option for controlled comparison.

## Gate

Local correctness and quality gates pass. The Phase 22 Kaggle run must compare
the same model, GPU, concurrency matrix, repetitions, retained-past setting,
stage profiling, memory accounting, and cleanup assertions. Promote only if
integrated throughput improves and the full model-past capacity trade-off is
documented.

If compaction remains dominant after this gate, the next phase is direct
integration with the Transformers cache object or a fused cache-state update,
not another scalar page-write change.

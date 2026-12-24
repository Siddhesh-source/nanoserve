# Phase 23 learning handoff

NanoServe's Phase 22 optimization removed full-past concatenation but still
performed one retained-KV copy per request and transformer layer. Research on
PagedAttention and FlashInfer led to a shared token arena: each request owns a
logical span, while a decode batch appends current K/V with one indexed write
per layer. Hugging Face still receives the same contiguous legacy cache view,
so the change does not alter token semantics.

The local result is conditional: the arena is slower at batch 1/4 but 1.45x and
1.57x faster for isolated cache movement at batch 16/32. The full suite is
green at 258 passed, 7 skipped, and 90.59% coverage. This is not yet a GPU or
end-to-end serving claim. The remaining engineering question is the crossover
policy: use the old low-batch path and the arena only when enough concurrent
requests amortize indexed movement. Kaggle is intentionally blocked until a
local RTX 3050 profile validates that policy and memory lifecycle.

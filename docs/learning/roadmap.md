# NanoServe Engineering Learning Roadmap

This directory is maintained by the explicit `$engineering-learning` skill. It records understanding, not just implementation completion.

## Current project phase

Model loading and decoding is implemented and merged. The next engineering phase is the paged KV cache. Full TinyLlama 1.1B validation on the local RTX 3050 is the immediate model-runtime follow-up.

## Phase order

1. Model loading, tokenization, logits, greedy decoding, sampling, and correctness.
2. KV-cache fundamentals and paged cache memory management.
3. Continuous batching and scheduler state.
4. OpenAI-compatible API and streaming.
5. Benchmark methodology and reproducible performance analysis.
6. Prefix caching, speculative decoding, chunked prefill, and quantization.

## Priority rule

Teach P1 concepts needed to understand and defend the phase first, then P2 concepts needed to maintain and extend it. Defer P3 syntax and framework details until they block the user.

# Phase 6: Direct Paged Attention

## Decision

NanoServe now has a correctness-first direct paged-attention path for
GPT-NeoX decode. The path is deliberately architecture-specific: it uses the
GPT-NeoX layer projections and rotary embedding implementation, while the
authoritative key/value tensors remain owned by `PagedKVCache`.

The implementation is a PyTorch reference path, not a claim of a production
fused kernel. It establishes a testable semantic baseline before introducing
Triton or CUDA-specific behavior.

## Why this phase exists

The earlier integrated backend stored K/V in fixed-size blocks, but decode
reconstructed each request into compact `past_key_values` tensors before
calling Hugging Face. That preserved correctness, but erased much of the
benefit of paging in the hottest operation:

```text
block table -> compact per-request K/V -> padded batch -> attention
```

Phase 6 changes the decode path to:

```text
block table -> direct block gather -> attention -> next-token logits
```

The attention primitive reads only the blocks addressed by each sequence and
trims the final block using the logical sequence length. Sequences may have
different lengths and may cross different numbers of blocks in the same
decode batch.

## Implementation map

| Component | Location | Responsibility |
|---|---|---|
| Physical block gather | `nanoserve/cache.py:gather_blocks` | Exposes block-shaped storage without flattening it into compact sequences. |
| Reference attention | `nanoserve/paged_attention.py:paged_decode_attention` | Computes one decode attention step from paged K/V blocks. |
| GPT-NeoX adapter | `nanoserve/engine.py:HuggingFaceBackend._decode_gpt_neox_paged` | Reproduces GPT-NeoX QKV, RoPE, residual, MLP, normalization, and output-head flow. |
| Generic fallback | `nanoserve/engine.py:HuggingFaceBackend.decode` | Keeps compact Hugging Face `past_key_values` for unsupported architectures and test doubles. |

## Decode flow

For each transformer layer, NanoServe applies layer normalization, computes QKV,
applies the model rotary embedding, gathers the addressed historical blocks,
appends the current token's projected K/V for causal attention, applies the
dense projection/residual/MLP path, and writes the current K/V token into its
slot. The current token must be included in attention; omitting it produces
correct-looking first tokens but drifts on the second decode step.

The scheduler has already reserved the new token slot. The direct kernel
receives the historical length and an explicit current K/V pair, so it never
reads the newly reserved slot before the current projection is written.

## Correctness evidence

Tests cover dense-vs-paged attention equivalence, grouped-query head expansion,
invalid head-count rejection, GPT-NeoX decode token parity with the Hugging Face
full-prefix reference, and a guard that fails if direct decode calls
`read_batch`. Existing lifecycle tests continue to cover allocation,
completion, cancellation, and backend failure cleanup.

The serving contract is token parity for the same weights, token IDs, dtype,
and greedy sampler. Floating-point operation order can produce small logit
differences, so numerical tolerances must be recorded separately from token
correctness.

## Benchmark method

```bash
python -m benchmarks.paged_attention --device cpu --output-dir results
python -m benchmarks.paged_attention --device cuda --output-dir results
```

The benchmark uses seed 42, sequence length 127, block size 16, eight heads,
head dimension 32, five warmups, and ten timed repetitions at batch sizes 1,
4, 16, and 32. It writes `results/paged_attention_reference.csv`.

This is a tensor-level microbenchmark, not end-to-end model throughput. The
reference implementation loops over rows for clarity, so it may be slower than
a fused kernel. That is an honest baseline for the next optimization phase.

## Limitations and next decision gate

GPT-NeoX is the only direct adapter in this phase. Prefill still uses the
Hugging Face forward path. The reference path is not fused, and cache eviction,
prefix sharing, and quantized KV remain separate concerns.

A Triton kernel is justified only if profiling shows this reference attention
dominates decode time and the kernel preserves the same correctness suite.

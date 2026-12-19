# Authoritative Paged KV Integration

## Question

Does integrated inference reconstruct model KV state from the paged cache while
preserving token correctness and request cleanup?

## What changed

The scheduler now allocates physical capacity before prefill, but advances
logical cache length only when a prefill chunk or decode token is materialized.
The Hugging Face backend reads prior K/V tensors from the cache block tables and
writes newly produced K/V tensors back into those blocks. It no longer keeps a
persistent per-request `past_key_values` dictionary.

The cache also exposes vectorized block-table reads and separate logical-token,
reserved-token, and physical-padding metrics. This makes cache ownership and
internal fragmentation observable instead of inferred from allocation counts.

## Verification

| Evidence | Result |
|---|---:|
| Cache and engine focused tests | 21 passed |
| Full local suite | 133 passed, 4 skipped |
| Black and flake8 on changed files | Passed |
| Real CUDA smoke, 1 request | 72.07 tok/s, 23.18 ms p95 TTFT |
| Real CUDA smoke, 4 requests | 86.32 tok/s, 87.57 ms p95 TTFT |

The smoke model was `hf-internal-testing/tiny-random-GPTNeoXForCausalLM`, using
fp16 on the local RTX 3050 with CUDA 11.8, four generated tokens, and one
repetition. These numbers are a bounded correctness/performance smoke, not a
stable throughput claim.

## Interpretation and limits

The implementation now proves cache-authoritative lifecycle behavior through
the real model path, including mixed request batching and terminal cleanup. It
does not yet execute transformer attention directly over non-contiguous blocks:
the Hugging Face model still receives compact tensors reconstructed from the
cache. Direct paged attention, prefix sharing, speculative decoding, and custom
kernels remain separate phases because each needs its own correctness and
performance acceptance suite.

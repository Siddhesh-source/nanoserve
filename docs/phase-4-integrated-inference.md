# Phase 4: Integrated Prefill/Decode Inference

## What changed

The scheduler foundation now owns request admission, prompt prefill, decode,
KV capacity, cancellation, failure cleanup, and latency metrics. The
`HuggingFaceBackend` runs correctness-first `past_key_values` inference and
mirrors newly produced K/V slices into the paged cache.

## Lifecycle

```text
WAITING --capacity available--> PREFILL --prompt complete--> DECODE
   ^                                |                         |
   |                                +--backend failure------> FAILED
   |                                                          |
   +--------------------slot refill <--- COMPLETED/CANCELLED-+
```

Each admitted request reserves blocks for its prompt and requested generation
budget. This conservative reservation prevents a running request from reaching
a decode step with no KV space left. Blocks are released on every terminal
path.

## Verification

- 6 integration tests cover prefill chunking, completion release, capacity
  blocking, cancellation, backend failure, and the Hugging Face adapter.
- Local GPU smoke test passed on an NVIDIA GeForce RTX 3050 A Laptop GPU with
  CUDA 11.8 using the tiny Hugging Face GPTNeoX test model.
- Full local suite: 128 passed, 4 skipped.

## Known performance boundary

The correctness-first Hugging Face adapter keeps variable-length past states
per request and processes them independently. It is an integration baseline,
not the final high-throughput kernel path. The next optimization should batch
requests with compatible cache lengths and eventually gather paged blocks
directly in a fused attention implementation.

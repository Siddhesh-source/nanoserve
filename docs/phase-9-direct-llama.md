# Phase 9: Direct Llama paged decode experiment

## Decision

NanoServe now contains an opt-in direct Llama decode path that reads paged KV
blocks and preserves token parity with Hugging Face. It is not enabled by
default because the current Python/reference and SDPA implementations are slower
than the generic Hugging Face backend on the required single-request workload.

Enable it only for controlled experiments with:

```python
HuggingFaceBackend(model, cache, use_direct_attention=True, use_direct_llama=True)
```

## Correctness

The RTX 3050 TinyLlama 1.1B smoke matched Hugging Face for multiple decode
steps, and cold/warm scheduler generations remained identical. The implementation
handles Llama grouped-query attention, rotary embeddings, residuals, and
block-addressed K/V storage.

## Performance result

Workload: TinyLlama 1.1B, RTX 3050, fp16, 128 prompt tokens, 120 cached tokens,
8 suffix tokens, three trials after one CUDA warmup.

| Backend | Warm TTFT range | Reduction range |
|---|---:|---:|
| Generic Hugging Face past path | 85.63–92.14 ms | 53.5–56.6% |
| Direct Llama paged path | 161.11–169.18 ms | 52.5–55.0% |

The direct path is correct but slower because its current attention implementation
still gathers/materializes intermediate tensors and runs Python-side layer
orchestration. It remains opt-in so the default result does not regress.

## Next optimization gate

The direct path should not become default until a fused paged-attention kernel or
an equivalent batched implementation beats the generic backend on identical
single-request and 1/4/16/32-concurrency workloads while retaining token parity.
This is a measured no-go decision, not an abandoned optimization opportunity.

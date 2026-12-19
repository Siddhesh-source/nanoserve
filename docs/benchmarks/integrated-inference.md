# Integrated Inference Smoke Validation

## Question

Do the scheduler, Hugging Face backend, sampler, and paged cache execute as one
correct lifecycle without leaking request state or KV blocks?

## Coverage

- Chunked prefill with a configurable token budget
- Decode after prompt completion
- KV reservation for prompt plus generation budget
- Completion and block release
- Cancellation and block release
- Backend failure and block release
- Hugging Face `past_key_values` execution
- K/V writes into the paged cache
- Backend state release after terminal requests

## Recorded result

The integration tests are included in the full local suite: `129 passed, 4
skipped`. A real CUDA smoke test passed on the RTX 3050 using
`hf-internal-testing/tiny-random-GPTNeoXForCausalLM`, CUDA 11.8, and fp16.

The smoke test proves that the real prefill/decode/cache path executes and
cleans up. It is not a throughput benchmark and should not be used as one.

## Metrics available

`PrefillDecodeScheduler.metrics()` exposes completed requests, generated
tokens, median/p95/p99 TTFT, median queue time, batch utilization, and allocated
or free KV blocks. The real GPU benchmark records these values alongside
throughput and peak memory.

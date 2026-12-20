# Fair Chunked Prefill

## Question

When a long prompt and a short prompt arrive together, does fair chunked
prefill reduce short-request starvation without exceeding the scheduler's total
prefill budget?

## Implementation

`PrefillDecodeScheduler` now supports two explicit policies:

- `insertion`: existing behavior, where requests are consumed in insertion
  order until the step budget is exhausted.
- `fair`: round-robin chunks up to `prefill_chunk_size`, preserving the total
  `prefill_budget_tokens` while allowing shorter prompts to reach decode.

The default remains `insertion` until a real workload shows that fairness's
short-request latency benefit outweighs its extra prefill round. `fair` is
available as an explicit policy for latency-sensitive deployments and A/B
comparison.

## Reproduction

```bash
python -m benchmarks.chunked_prefill --output results/chunked_prefill.csv

# Real Hugging Face CUDA smoke/comparison
python -m benchmarks.chunked_prefill_real \
  --model hf-internal-testing/tiny-random-GPTNeoXForCausalLM \
  --dtype float16 --warmups 1 --repetitions 3 \
  --output results/chunked_prefill_real.csv
```

Default workload: one 1,024-token prompt and one 8-token prompt, two maximum
output tokens each, a 64-token scheduler budget, and 16-token fair chunks. The
benchmark is a scheduler-policy measurement using a deterministic backend. It
is not a model or GPU throughput claim.

## Metrics

The CSV records scheduler steps, p95 TTFT, p95 inter-token latency, p95 prefill
wait steps, short-request TTFT, and chunk count. The key acceptance signal is
that the short request reaches decode while the long request is still being
prefilled, while the total prefill tokens per step never exceed the configured
budget.

## Limitations

The policy benchmark isolates scheduling. The real-model script includes model
execution and CUDA synchronization but uses the tiny Hugging Face test model as
an integration smoke, not as a TinyLlama or production throughput claim.

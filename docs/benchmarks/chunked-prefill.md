# Adaptive Chunked Prefill

## Question

When a long prompt and a short prompt arrive together, can adaptive chunked
prefill preserve short-request latency without the extra mixed prefill pass that
reduced overall throughput under fair round-robin scheduling?

## Implementation

`PrefillDecodeScheduler` supports three explicit policies:

- `insertion`: existing behavior, where requests are consumed in insertion
  order until the step budget is exhausted.
- `fair`: round-robin chunks up to `prefill_chunk_size`, preserving the total
  `prefill_budget_tokens` while allowing shorter prompts to reach decode.
- `adaptive`: schedules prompts that can finish within one chunk alone first;
  when no such prompt exists, it returns to insertion-order full-budget chunks.
  This isolates short-request completion from long-prompt prefill work.

The default remains `insertion` until a real workload shows that fairness's
short-request latency benefit outweighs its extra prefill round. `fair` is
available as explicit policies for latency-sensitive deployments and A/B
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

## Recorded real-model CUDA result

Median of three complete runs after one warmup on an RTX 3050 Laptop GPU (4 GB),
CUDA PyTorch 2.7.1+cu118, using
`hf-internal-testing/tiny-random-GPTNeoXForCausalLM` in fp16. Each run used one
128-token prompt, one 8-token prompt, a 32-token prefill budget, an 8-token
chunk limit, and four generated tokens per request. CUDA was synchronized before
timing and after completion.

| Policy | Throughput (tok/s) | p95 TTFT (ms) | Short TTFT (ms) | p95 inter-token (ms) | p95 prefill wait (steps) |
|---|---:|---:|---:|---:|---:|
| insertion | 33.87 | 171.82 | 171.82 | 36.73 | 4 |
| fair | 26.48 | 249.60 | 59.26 | 51.41 | 0 |
| adaptive | 29.24 | 220.60 | 30.33 | 57.41 | 1 |

Adaptive improves short TTFT by 48.8% versus fair and by 82.3% versus
insertion. It also recovers 10.4% throughput versus fair, but does not beat
insertion on overall throughput or p95 TTFT. It remains opt-in; insertion is
still the default. This is real model/CUDA integration evidence, but the tiny
test model is not a production throughput baseline.

## TinyLlama threshold sweep

The optimization gate repeated the comparison with
`TinyLlama/TinyLlama-1.1B-Chat-v1.0` on the same RTX 3050. The run used fp16,
one warmup, three repetitions, one 128-token prompt, one 8-token prompt, a
32-token budget, an 8-token chunk size, and four generated tokens. Median
allocated GPU memory was 2,213.96 MiB.

| Policy / threshold | Throughput (tok/s) | p95 TTFT (ms) | Short TTFT (ms) | p95 inter-token (ms) | p95 wait (steps) |
|---|---:|---:|---:|---:|---:|
| insertion | 7.37 | 763.26 | 763.26 | 197.51 | 4 |
| fair | 6.03 | 1,093.05 | 260.82 | 228.73 | 0 |
| adaptive / default (8) | 6.68 | 977.16 | 155.95 | 211.42 | 1 |
| adaptive / 4 | 7.52 | 771.84 | 771.84 | 178.57 | 4 |
| adaptive / 8 | 6.65 | 973.19 | 143.87 | 222.04 | 1 |
| adaptive / 16 | 6.98 | 936.32 | 141.13 | 220.09 | 1 |

Threshold 4 is the aggregate-throughput choice, but it does not isolate the
8-token request. Thresholds 8 and 16 reduce short TTFT by about 80% versus
insertion, at the cost of higher aggregate p95 TTFT. No threshold dominates
insertion across both objectives, so threshold selection remains an explicit
deployment choice and adaptive is not promoted to the default.

## Metrics

The CSV records scheduler steps, p95 TTFT, p95 inter-token latency, p95 prefill
wait steps, short-request TTFT, and chunk count for all three policies. The key
acceptance signals are that adaptive short requests reach decode before long
prompts finish and that the total prefill tokens per step never exceed the
configured budget.

## Limitations

The policy benchmark isolates scheduling. The real-model script includes model
execution and CUDA synchronization but uses the tiny Hugging Face test model as
an integration smoke, not as a TinyLlama or production throughput claim.

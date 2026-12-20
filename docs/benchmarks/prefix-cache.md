# Prefix KV-cache benchmark

## What this measures

This benchmark measures the prompt-token work avoided when several requests
share the same complete KV-cache prefix. It runs the real NanoServe scheduler
and cache allocator with a counting backend. The backend records which prompt
tokens the scheduler sends to prefill, but does not execute transformer weights.

That boundary is intentional: the result is evidence for cache and scheduler
policy, not a claim about GPU TTFT or end-to-end serving throughput.

## Workload and command

```bash
python -m benchmarks.prefix_cache --output-dir results
```

The deterministic workload uses a 12-token reusable prefix, a four-token
request-specific suffix, one generated token, and concurrency levels 1, 4, 16,
and 32. Only complete four-token blocks are reusable. Three repetitions are
run and the middle observation is reported.

Artifacts:

- `results/prefix_cache_policy.csv` — raw cold/warm work and timing values.
- `results/prefix_cache_policy.png` — prompt tokens sent to the backend.

For real serving evidence on the local RTX 3050, run:

```bash
python -m benchmarks.prefix_cache_real --device cuda --output-dir results
```

This loads `TinyLlama/TinyLlama-1.1B-Chat-v1.0` by default and writes
`results/prefix_cache_real.csv`. It warms the CUDA execution path before timing,
then reports cold and warm TTFT, prefill work, model, device, and prompt size.
The run is one paired observation; use repeated runs and report their median
before making a stable performance claim.

## Interpretation

With a prefix hit, the scheduler starts each request at the longest matching
complete block and sends only the suffix to prefill. The expected reduction is
12 of 16 prompt tokens per request, or 75% for this workload. The cache still
allocates private blocks for later writes and uses copy-on-write before a
shared block is mutated.

The result demonstrates three concrete properties:

1. Prompt work scales with the non-shared suffix rather than the full prompt.
2. Reuse is restricted to complete blocks, avoiding partial-block aliasing.
3. Shared KV blocks remain safe because mutation creates a private physical
   block for the writing sequence.

The policy run does not demonstrate a 75% TTFT reduction. Actual latency also includes
tokenization, model launch overhead, attention, memory bandwidth, scheduling,
and decode work. A future real-model benchmark should report TTFT on the RTX
3050 and compare identical cold and warm request sets.

### Recorded local run

The local TinyLlama cache contains configuration and tokenizer files plus an
incomplete model blob, but no complete model-weight file. Offline execution
therefore failed explicitly instead of using a partial artifact. The same real
CUDA path was validated with the fully cached public test model
`hf-internal-testing/tiny-random-GPTNeoXForCausalLM`:

| Model | Device | Prompt / cached prefix | Cold TTFT | Warm TTFT | Reduction |
|---|---|---:|---:|---:|---:|
| tiny-random-GPTNeoXForCausalLM | RTX 3050, CUDA, fp16 | 32 / 24 tokens | 44.46 ms | 42.27 ms | 4.9% |

This is one warmed paired trial, not a stable serving claim, and the test model
is not TinyLlama. It confirms the full real-model path and shows that reducing
prefill work does not guarantee a proportional TTFT reduction for a tiny model:
fixed decode and launch costs dominate. The 1.1B acceptance measurement remains
blocked until the complete TinyLlama weights are available; no inferred number
is substituted.

## Failure modes covered by tests

The unit suite verifies longest-prefix selection, no match for a mismatched
prefix, copy-on-write isolation, clearing the index while requests are live,
and scheduler omission of cached prompt tokens.

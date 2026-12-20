# Phase 12 — Scheduler-Integrated Speculative Decoding

## Decision

NanoServe now has a scheduler-level speculative decoding seam. The scheduler
can request a bounded verified window, commit the accepted tokens to the
authoritative paged cache, and retire or fail a request without leaking cache
state. The implementation is correctness-first: the current Hugging Face
adapter uses the existing model-level speculative decoder and then materializes
the accepted K/V tensors through a second prefill pass.

That design is an integration milestone, not a throughput win. The speed gate
remains open until a compatible smaller draft model is measured on CUDA and the
extra K/V materialization is removed or shown to be amortized.

## Why this phase matters

Model-level speculative decoding knows how to propose and verify tokens, but a
serving engine also owns admission, cancellation, cache capacity, request
termination, and batching. Those responsibilities create a transaction:

```text
running request
    -> propose and verify bounded window
    -> append only verified-token capacity
    -> commit verified K/V and request state
    -> complete on EOS/max length, or roll back on failure
```

The scheduler must never expose a proposed token as committed state. A backend
failure must release the request's cache blocks, including pending speculative
state.

## Implementation map

| Concern | Implementation | Evidence |
|---|---|---|
| Capability negotiation | `HuggingFaceBackend.speculative_available` | Non-speculative backends retain normal decode |
| Bounded verification | `HuggingFaceBackend.decode_speculative` | Uses draft window and remaining-token budget |
| Transactional commit | `PrefillDecodeScheduler._run_speculative_decode` and `HuggingFaceBackend.commit_speculative` | Accepted window is appended and materialized at commit |
| EOS and max length | Scheduler lifecycle plus `eos_token_id` propagation | Completion releases cache and backend state |
| Failure cleanup | Scheduler `_fail_requests` and backend `release` | Commit-failure regression confirms zero request blocks |
| Observability | `scheduler.metrics()` | Proposed, accepted, fallback, rollback, and acceptance rate |
| Real benchmark | `benchmarks/speculative_scheduler.py` | 1/4/16/32 concurrency, warmups, repetitions, latency, throughput, cache, GPU memory, and legacy/direct comparison |

## Verification performed

Local verification covers fake-backend transactional commit and rollback,
commit-failure cleanup, capability fallback, real tiny GPT-NeoX scheduler
integration with Hugging Face output parity, and model-level greedy and
sampling speculative correctness. Black, flake8, and mypy are also part of the
local gate.

The real-model scheduler smoke test passed token-for-token with the Hugging
Face target-only reference. This is a correctness result, not a performance
result. The current local PyTorch installation is CPU-only, so no CUDA
throughput number is claimed here.

### Local A/B harness smoke

The comparison harness was executed with `hf-internal-testing/tiny-random-
GPTNeoXForCausalLM` as both target and draft on the local CPU, FP32, one
repetition, zero warmups, and one generated token. This deliberately small run
validates orchestration and direct-versus-legacy accounting; it is not evidence
for the RTX 3050 serving target.

| Concurrent requests | Legacy commit ms | Direct commit ms | Direct reduction |
|---:|---:|---:|---:|
| 1 | 18.439 | 12.700 | 31.1% |
| 4 | 53.045 | 44.038 | 17.0% |
| 16 | 214.007 | 185.639 | 13.3% |
| 32 | 427.613 | 358.246 | 16.2% |

All four smoke points had 100% acceptance. Because this was a single cold CPU
measurement with a same-size draft, the result is limited to confirming that
direct commit removes work relative to the retained legacy path. It does not
establish speculative speedup over normal decoding.

## Reproduction

Use a target and a smaller compatible draft with the same tokenizer vocabulary:

```bash
python -m benchmarks.speculative_scheduler \
  --target-model TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
  --draft-model <compatible-smaller-draft> \
  --device cuda --dtype float16 \
  --warmups 1 --repetitions 3 \
  --output results/speculative_scheduler.csv
```

The CSV contains one row per repetition for normal, `speculative_legacy`, and
`speculative_direct` modes at 1, 4, 16, and 32 concurrent requests. The legacy
row is the previous implementation's second-prefill commit and the direct row
is the optimized verified-KV commit. Report median elapsed time and
throughput per concurrency, plus p95 TTFT, p95 inter-token latency, acceptance
rate, fallback tokens, and peak GPU memory. Compare modes only when target,
prompt, output budget, dtype, device, and repetition policy are identical.

## Known limitation and next optimization

The current backend verifies from the full logical context. The direct path now
captures the final target K/V state and writes only the accepted suffix into
the paged cache. The benchmark retains the previous second-prefill path as a
controlled legacy comparison. A real CUDA speedup is still not claimed until a
compatible smaller draft model is measured on the RTX 3050; same-model CPU
results are useful for regression detection, not serving-performance claims.

## Research basis

The design follows the draft/propose and target/verify structure from
[Speculative Sampling](https://arxiv.org/abs/2211.17192), treats verification as
a bounded block operation informed by
[Block Verification](https://arxiv.org/abs/2403.10444), and keeps cache
ownership aligned with the lifecycle described in
[vLLM's speculative decoding documentation](https://docs.vllm.ai/en/stable/features/speculative_decoding/).

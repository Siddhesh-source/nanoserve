# Optimization gate: retained model KV state

## Target and controlled baseline

The target was to reduce NanoServe's high-concurrency decode overhead exposed
by the Phase 14 vLLM comparison without changing generated tokens or cleanup.
The exact baseline used the same branch before `reuse_model_past`:

- TinyLlama 1.1B, float16, Tesla T4;
- Python 3.13.16, Torch 2.14.0, Transformers 5.20.2, CUDA 13.0, vLLM 0.35.0;
- deterministic prompts at concurrency 1, 4, 16, and 32;
- one warmup, three synchronized measured repetitions, eight new tokens.

## Root cause and strategy

The generic backend reconstructed each request's legacy KV tensors from paged
blocks on every decode step, then converted them to the installed Transformers
cache container. Repeated device movement, concatenation, and conversion
compounded with active-request count. The selected strategy retains an
execution-local model-past mirror while leaving paged KV authoritative. This
follows the serving-system separation between logical KV ownership and the
model execution view used by PagedAttention/vLLM. Non-prefix reuse was rejected
because it changes attention semantics and needs a separate correctness gate.

## Implementation

- Added `reuse_model_past=False` to `HuggingFaceBackend`.
- Retained per-request legacy KV after successful prefill/decode.
- Sliced retained state for first-decode correction and fell back to paged
  reconstruction when a mirror was absent.
- Cleared retained state in `release()`.
- Added the benchmark flag and JSON metadata.
- Added a regression test for cache-read avoidance and release cleanup.

## Measured result

| Concurrent | Baseline tok/s | Optimized tok/s | Change | vLLM tok/s | Optimized / vLLM | p95 TTFT | Peak MB | Cleanup |
|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 1 | 25.47 | 29.60 | +16.2% | 36.83 | 80.4% | 68.20 ms | 2,110.9 | pass |
| 4 | 48.10 | 60.64 | +26.1% | 135.11 | 44.9% | 198.90 ms | 2,118.1 | pass |
| 16 | 82.87 | 118.06 | +42.5% | 307.99 | 38.3% | 401.70 ms | 2,145.4 | pass |
| 32 | 95.89 | 140.10 | +46.1% | 425.21 | 32.9% | 669.60 ms | 2,183.0 | pass |

NanoServe scaling improved from 3.76x to 4.73x between concurrency 1 and 32.
The high-concurrency gap remains real: optimized NanoServe reaches 32.9% of
vLLM at 32 requests, below the project's 50-70% target.

## Promotion decision

**Promote as an opt-in generic-backend optimization.** It is safe under the
lifecycle tests and materially improves the real-model matrix. It is not the
default because duplicate model-past memory has not been capacity-tested under
long contexts or near admission limits. Peak Torch memory was effectively
unchanged for this short workload, but vLLM's allocator reports 0 MB through
Torch, so no memory-efficiency claim is made.

## Remaining blocker and next experiment

Run a long-context capacity matrix at concurrency 1/4/16/32 with and without
retained model past, reporting model-KV bytes, paged-KV bytes, admission
failures, cleanup, and throughput. Separately add allocator-aware vLLM memory
collection. If capacity loss is unacceptable, retain this as opt-in and test a
modern cache-object reuse path that avoids legacy conversion without keeping a
second full tensor copy.

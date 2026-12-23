# Optimization gate: incremental retained model-KV reservations

## Target and baseline

The Phase 15 baseline used worst-case reservations: prompt plus
`max_new_tokens` for every admitted request. The target was to reduce reserved
retained-KV capacity without violating the configured budget, losing requests,
or deadlocking active decode.

The intended GPU comparison is TinyLlama-1.1B, float16, RTX 3050, 128 prompt
tokens, 32 output tokens, concurrency 1/4/16/32, one warmup, three repetitions,
and synchronized CUDA timing. CUDA is unavailable here, so the measured smoke
comparison used TinyLlama on CPU, float32, 8 prompt tokens, 2 output tokens,
concurrency 1/4, zero warmups, and one repetition.

## Root cause

Full-output reservations are safe but pessimistic. A one-token lookahead policy
alone is not enough: if several active requests consume all budget and each
needs another token, none can progress. The first draft exposed this liveness
failure in local reasoning before it was merged.

## Research and design choice

The selected design keeps paged KV as authoritative, consistent with the
PagedAttention model, and treats the retained Hugging Face past as a reclaimable
mirror. When memory pressure prevents the next decode reservation, the
scheduler evicts non-selected mirrors and later reconstructs them from paged
KV. This follows the same separation between logical sequence state and
physical block placement used by mature paged serving designs.

Rejected alternatives:

1. One-token lookahead without eviction was rejected because it can deadlock.
2. Returning to full reservations everywhere would preserve safety but would
   leave the measured capacity drawback unchanged.
3. GPU allocator polling was rejected because it is process- and allocator-
   dependent and cannot provide deterministic per-request admission safety.

## Implementation

- Added `retained_model_past_reservation_policy` with `worst_case` default and
  opt-in `incremental` mode.
- Added backend `evict_model_past` contract and implementation.
- Added pre-decode growth accounting and a no-progress eviction path.
- Kept speculative decoding on worst-case reservations.
- Added tests for progress under pressure, oversized requests, estimator and
  failure behavior, and cleanup.
- Extended the real-model benchmark to compare unbounded, worst-case, and
  incremental policies.

## Before/after evidence

| CPU smoke case | Throughput tok/s | Peak reserved bytes | Peak retained bytes | Peak waiting | Cleanup |
|---|---:|---:|---:|---:|:---:|
| Worst-case, concurrency 4 | 3.44 | 901,120 | 720,896 | 2 | pass |
| Incremental, concurrency 4 | 3.71 | 811,008 | 720,896 | 2 | pass |

The incremental run reduced peak reservation by 10.0% in this small smoke
workload and completed all four requests. The result is not a GPU performance
claim and is too small for a stable throughput conclusion.

## Promotion decision

Promote incremental reservation as an opt-in capacity policy. Keep worst-case as
the default because incremental mode can add reconstruction overhead and its
GPU trade-off is not measured yet.

## Remaining blocker and next experiment

The remaining blocker is missing RTX 3050 evidence. Run:

```powershell
py -3.10 -m benchmarks.retained_kv_admission `
  --device cuda --prompt-tokens 128 --max-new-tokens 32 `
  --concurrencies 1,4,16,32 --budget-slots 4 `
  --warmups 1 --repetitions 3 `
  --output results/retained_kv_admission
```

Compare worst-case and incremental throughput, p95 TTFT, p95 inter-token
latency, peak retained bytes, eviction count, waiting pressure, and cleanup on
identical hardware and workload.

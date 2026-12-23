# Optimization gate: retained model KV capacity

## Target

Close the capacity gap left by the retained model-KV throughput optimization by
measuring its real memory footprint under longer prompts and 1/4/16/32 active
requests. The decision must preserve cleanup and avoid making a memory claim
from vLLM's invalid Torch allocator reading.

## Root cause

`reuse_model_past` keeps a model execution view after each successful forward,
while the paged cache remains authoritative. This removes reconstruction work
but duplicates KV tensors. The duplicate size is proportional to layers,
heads, head dimension, token length, and active requests.

## Implemented

- Added `retained_model_past_bytes` and
  `retained_model_past_requests` instrumentation.
- Added `benchmarks/retained_kv_capacity.py` with both modes, real-model CUDA
  execution, synchronized timing, CSV/JSON/PNG artifacts, and cleanup checks.
- Added regression coverage for byte accounting and release cleanup.
- Added a classified benchmark page and updated the benchmark index.

## Measured result

RTX 3050, TinyLlama 1.1B, float16, 128 prompt tokens, 32 generated tokens,
one warmup, three repetitions:

| Concurrent | Reconstruction tok/s | Retained tok/s | Retained KV MiB | Peak CUDA MiB | Cleanup |
|---:|---:|---:|---:|---:|:---:|
| 1 | 11.79 | 12.63 | 3.39 | 2,139.4 | pass |
| 4 | 23.54 | 29.48 | 13.58 | 2,230.9 | pass |
| 16 | 35.22 | 84.27 | 54.31 | 2,596.8 | pass |
| 32 | 69.63 | 90.30 | 108.62 | 3,083.4 | pass |

The retained path improved throughput by 7.1%, 25.2%, 139.3%, and 29.7% at
1/4/16/32 concurrency. The retained mirror grows linearly and reaches 108.62
MiB at 32 requests for this workload. Peak CUDA allocation was unchanged in
the recorded cells because the model/cache execution path dominated the Torch
counter; the direct retained-byte metric is the more useful evidence here.

## Decision

**Keep opt-in.** The capacity concern is no longer unmeasured, but this run
does not test exhaustion. The memory trade-off is acceptable for a controlled
throughput mode, not for the default on a 4 GB GPU.

## Remaining blocker

Run an admission-pressure sweep with a fixed cache budget and longer prompts,
then record the maximum successful concurrency for both modes. Separately,
allocator-aware vLLM memory collection remains an external follow-up because
the current offline API does not expose a trustworthy value through Torch.

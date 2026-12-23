# Optimization gate: fixed-budget retained model-KV admission

## Target and baseline

The target is admission safety: a configured retained model-KV budget must not
be exceeded by worst-case admitted requests, and all reservations must be
released on completion, cancellation, and failure. The real-model comparison
uses TinyLlama-1.1B, fp16 on the RTX 3050, 128 prompt tokens, 32 output tokens,
concurrency 1/4/16/32, one warmup, three repetitions, and CUDA synchronization.
That GPU matrix is pending because CUDA is unavailable in this environment.

The available verification used the same benchmark on CPU with TinyLlama,
float32, 16 prompt tokens, 4 output tokens, concurrency 1/4, zero warmups, and
one repetition. It is integration evidence, not GPU performance evidence.

## Classification and root cause

This was a capacity and operability issue. The scheduler previously accounted
for authoritative paged KV blocks, but `reuse_model_past=True` allocated a
second per-request KV mirror inside the backend after admission. There was no
contract for estimating or reserving that memory, so a fixed model-side budget
could not be enforced.

## Strategy

The selected strategy is an opt-in reservation ledger, similar in principle to
bounded admission used by serving schedulers: the backend reports whether it
retains model past and estimates bytes for a full prompt plus maximum output;
the scheduler reserves that amount before admission and releases it with the
request lifecycle. The estimate uses model dtype rather than cache dtype so it
matches the retained tensors. The option remains disabled by default.

Alternative strategies were not promoted:

1. Measuring current GPU allocation at admission is too late and is allocator
   dependent, so it cannot provide a deterministic per-request admission bound.
2. Reserving only the prompt length would permit a request to exceed the budget
   during decode as its retained past grows.
3. Automatically discovering a GPU-memory fraction would make behavior depend
   on unrelated processes and allocator state; it is out of scope until a
   separate process-isolation and observability phase.

## Implementation and tests

- Added the typed retained-past estimate contract.
- Added `max_retained_model_past_bytes` to `PrefillDecodeScheduler`.
- Added reservation metrics and fail-closed validation.
- Added completion, cancellation, and failure cleanup coverage.
- Added `benchmarks/retained_kv_admission.py` and classified documentation.

## Before/after evidence

| Case | Before | After | Interpretation |
|---|---|---|---|
| Retaining backend, budget configured | No model-side reservation; all requests could be admitted until paged KV filled | Requests are admitted only when worst-case reservation fits | Safety behavior improved |
| CPU smoke, concurrency 4, one-request budget | Not measured by old implementation | 3 waiting, 4 completed, cleanup pass | Reservation pressure is observable and lifecycle-safe |
| Existing backend with budget unset | Existing behavior | Existing behavior | Backward compatible |

The CPU smoke measured 5.49 tok/s unbounded and 3.39 tok/s fixed budget at
concurrency 4. This is an expected throughput trade-off from serializing work
under a one-request budget, not an optimization claim. The fixed-budget run
reported 901,120 reserved bytes and 856,064 peak retained bytes, with all
reservations released at cleanup.

## Promotion decision

Promote the reservation mechanism as an opt-in safety feature. Do not enable it
by default and do not claim a GPU throughput or memory improvement until the
RTX 3050 matrix is run. The conservative full-length reservation is the known
trade-off.

## Remaining blocker and next experiment

Remaining blocker: RTX 3050 CUDA evidence is unavailable in this execution
environment. Owner: the next local GPU run. Exact next experiment:

```powershell
py -3.10 -m benchmarks.retained_kv_admission `
  --device cuda --prompt-tokens 128 --max-new-tokens 32 `
  --concurrencies 1,4,16,32 --budget-slots 4 `
  --warmups 1 --repetitions 3 --output results/retained_kv_admission
```

Compare the fixed-budget and unbounded rows on the same model, dtype, hardware,
warmup, repetitions, throughput, p95 TTFT, p95 inter-token latency, peak
retained bytes, waiting pressure, and cleanup status.

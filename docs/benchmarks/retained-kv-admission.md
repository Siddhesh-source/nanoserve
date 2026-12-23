# Retained KV admission pressure

## Question

Can the scheduler prevent retained model-KV reservations from exceeding a
fixed budget while preserving request ordering and lifecycle cleanup?

## Workload and method

The benchmark uses the real `TinyLlama/TinyLlama-1.1B-Chat-v1.0` model through
`PrefillDecodeScheduler` and `HuggingFaceBackend(reuse_model_past=True)`. Each
request has the same deterministic prompt and output limit. The unbounded mode
has no retained-past budget. The fixed-budget mode reserves the worst-case KV
bytes for one request and leaves additional requests waiting until a completed
request releases its reservation.

The reservation is separate from the authoritative paged KV cache. It is a
conservative admission reservation, not a measurement of currently materialized
model past. The scheduler still enforces paged-cache capacity independently.

Command for the local RTX 3050:

```powershell
py -3.10 -m benchmarks.retained_kv_admission `
  --device cuda --prompt-tokens 128 --max-new-tokens 32 `
  --concurrencies 1,4,16,32 --budget-slots 4 `
  --warmups 1 --repetitions 3 `
  --output results/retained_kv_admission
```

## CPU smoke result

The current execution environment did not expose CUDA, so the available
evidence is a one-repetition CPU integration smoke run. It validates the real
model, scheduler, retained-past backend, fixed-budget waiting behavior, and
cleanup. It is not GPU performance evidence.

- Model: TinyLlama-1.1B-Chat-v1.0
- Hardware: CPU; CUDA unavailable
- Dtype: float32
- Prompt/output: 16 prompt tokens and 4 generated tokens
- Budget: one full request, 901,120 bytes
- Warmups/repetitions: 0/1

| Concurrent | Mode | Throughput tok/s | Peak waiting | Peak reserved bytes | Peak retained bytes | p95 TTFT ms | Cleanup |
|---:|---|---:|---:|---:|---:|---:|:---:|
| 1 | Unbounded | 1.06 | 0 | 0 | 811,008 | 2,981.3 | pass |
| 1 | Fixed budget | 2.34 | 0 | 901,120 | 811,008 | 971.3 | pass |
| 4 | Unbounded | 5.49 | 0 | 0 | 3,244,032 | 1,589.8 | pass |
| 4 | Fixed budget | 3.39 | 3 | 901,120 | 856,064 | 3,937.4 | pass |

The fixed budget admitted only one of four requests at a time and kept the
other three in the waiting queue. All four requests eventually completed, and
both the paged cache and retained model state were released. The single-request
throughput and latency differences are timing noise from one CPU repetition;
they are not an optimization claim.

## Interpretation and limits

The phase closes the admission-safety gap: the scheduler now has an explicit,
inspectable reservation ledger for retained model past. The budget is opt-in,
and backends that do not retain model past are unchanged. A retaining backend
without an estimator fails closed instead of silently bypassing the budget.

The CPU smoke run does not establish a throughput target, GPU memory limit, or
RTX 3050 serving result. Run the GPU command above before making a performance
claim. The current policy is intentionally conservative because it reserves
the request's full prompt plus maximum output length even when a request may
finish earlier. A future phase can evaluate adaptive reservations or spillover,
but those changes require separate correctness and memory-safety evidence.

Artifacts from the smoke run: `results/retained_kv_admission_cpu.csv`,
`results/retained_kv_admission_cpu.json`, and
`results/retained_kv_admission_cpu.png`.

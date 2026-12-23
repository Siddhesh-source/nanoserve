# Retained KV admission pressure

## Question

Can the scheduler prevent retained model-KV reservations from exceeding a
fixed budget while preserving request progress and lifecycle cleanup, and can
incremental reservations use less reserved capacity than worst-case admission?

## Workload and method

The benchmark uses the real `TinyLlama/TinyLlama-1.1B-Chat-v1.0` model through
`PrefillDecodeScheduler` and `HuggingFaceBackend(reuse_model_past=True)`. Each
request has the same deterministic prompt and output limit. The unbounded mode
has no retained-past budget. The fixed-budget mode reserves the worst-case KV
bytes for one request and leaves additional requests waiting until a completed
request releases its reservation.

The reservation is separate from the authoritative paged KV cache. The
`worst_case` policy reserves the full prompt plus maximum output. The
`incremental` policy reserves prompt KV plus one decode step, grows the
reservation before decode, and can evict an idle retained mirror while keeping
the request's authoritative paged KV. The evicted request reconstructs its
mirror when it is scheduled again. The scheduler still enforces paged-cache
capacity independently.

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
| 4 | Worst-case budget | 3.44 | 2 | 901,120 | 720,896 | 2,074.2 | pass |
| 4 | Incremental budget | 3.71 | 2 | 811,008 | 720,896 | 1,903.1 | pass |

The incremental smoke used an 8-token prompt, 2-token output limit, and a
two-request budget so that the policy difference was observable. It evicted an
idle retained mirror and reconstructed from paged KV later; all four requests
completed and cleanup passed. The JSON artifact also records the exact
`retained_model_past_evictions` count.

The fixed budget admitted only the capacity supported by the budget and kept
the remaining requests waiting. Incremental mode used 811,008 peak reserved
bytes versus 901,120 for worst-case mode in the smoke matrix, while keeping all
four requests progressing and cleaning up correctly. These are one-repetition
CPU measurements and are not GPU performance claims.

## Interpretation and limits

The phase closes the admission-safety gap while adding a bounded utilization
option. The scheduler has an explicit, inspectable reservation ledger for
retained model past. The budget is opt-in, and backends that do not retain model
past are unchanged. A retaining backend without an estimator or live eviction
support fails closed instead of silently bypassing the budget.

The CPU smoke run does not establish a throughput target, GPU memory limit, or
RTX 3050 serving result. Run the GPU command above before making a performance
claim. Incremental mode trades retained-mirror residency for reconstruction
work when it evicts an idle mirror. Speculative decoding remains on worst-case
reservations until multi-token commit accounting receives a separate gate.

Artifacts from the smoke run: `results/retained_kv_admission_cpu.csv`,
`results/retained_kv_admission_cpu.json`, and
`results/retained_kv_admission_cpu.png`.

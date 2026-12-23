# Retained model KV capacity

## Question

How much model-side KV memory does the opt-in `reuse_model_past` path retain,
and what throughput trade-off does it create under longer real-model prompts?

## Workload and method

- Model: `TinyLlama/TinyLlama-1.1B-Chat-v1.0`
- Hardware: NVIDIA GeForce RTX 3050 A Laptop GPU, 4,094 MiB
- Device/dtype: CUDA, float16
- Prompt: 128 deterministic tokens produced by the TinyLlama tokenizer
- Generation: 32 new tokens
- Concurrency: 1, 4, 16, and 32
- Timing: one warmup and three measured repetitions per mode/cell
- Synchronization: CUDA synchronized around each scheduler run
- Modes: authoritative paged reconstruction versus retained model past
- Cleanup: prefix cache cleared; allocated blocks and logical tokens checked

Command:

```powershell
py -3.10 -m benchmarks.retained_kv_capacity `
  --device cuda --prompt-tokens 128 --max-new-tokens 32 `
  --concurrencies 1,4,16,32 --warmups 1 --repetitions 3 `
  --output results/retained_kv_capacity
```

## Results

Values are medians across three measured repetitions. `Retained model KV` is
the peak duplicate model-side KV mirror. `Paged KV` is the live physical
storage consumed by the benchmark's authoritative paged cache.

| Concurrent | Reconstruction tok/s | Retained tok/s | Retained KV MiB | Paged KV MiB | Peak CUDA MiB | Cleanup |
|---:|---:|---:|---:|---:|---:|:---:|
| 1 | 11.79 | 12.63 | 3.39 | 2.75 | 2,139.4 | pass |
| 4 | 23.54 | 29.48 | 13.58 | 2.75 | 2,230.9 | pass |
| 16 | 35.22 | 84.27 | 54.31 | 2.75 | 2,596.8 | pass |
| 32 | 69.63 | 90.30 | 108.62 | 2.75 | 3,083.4 | pass |

The retained path improved throughput by 7.1%, 25.2%, 139.3%, and 29.7% at
concurrency 1/4/16/32. The large concurrency-16 change is workload-sensitive,
so it should not be generalized beyond this matrix. The retained model mirror
grew linearly with active requests and reached 108.62 MiB at 32 requests.

All cells cleaned up correctly. No admission failures occurred because each
cell deliberately allocates enough paged capacity to isolate the duplicate
model-KV cost. This is a capacity-observation benchmark, not proof that the
flag can admit arbitrary longer contexts on a 4 GB card.

## Interpretation and limits

The optimization has a real memory cost, but it is smaller than the total
4 GB-device budget for this 128-token workload. Longer prompts, larger output
limits, or more live requests will increase the retained mirror linearly. The
mode therefore remains opt-in and should be selected only when throughput is
worth the memory headroom.

The reported vLLM memory field from the separate comparison remains invalid:
vLLM's allocator was not visible through Torch's memory counter. This page
does not infer a vLLM memory comparison. A supported allocator-aware vLLM
measurement is still open.

Artifacts: `results/retained_kv_capacity.csv`,
`results/retained_kv_capacity.json`, and
`results/retained_kv_capacity.png`.

# Real GPU Throughput: Continuous versus Static Batching

## Question

Does the integrated real-model path improve throughput when requests are
scheduled continuously on the local GPU?

## Workload and method

- Hardware: NVIDIA GeForce RTX 3050 A Laptop GPU
- CUDA: 11.8
- Dtype: fp16
- Batch size: 4
- New tokens: 4 per request
- Concurrency: 1, 4, 16, and 32
- Warmup: one CUDA/model forward pass before timing
- Timing: synchronized CUDA timing around each policy run
- Command: `python -m benchmarks.real_throughput --device cuda --output-dir results`

TinyLlama weights were unavailable locally and the download did not progress.
The completed run therefore used the real locally available Hugging Face model
`hf-internal-testing/tiny-random-GPTNeoXForCausalLM`. This is genuine model
execution, but it is not a TinyLlama 1.1B result.

## Recorded result

| Requests | Continuous | Static | Speedup | Continuous p95 TTFT |
|---:|---:|---:|---:|---:|
| 1 | 29.75 tok/s | 45.59 tok/s | 0.65x | 88.38 ms |
| 4 | 45.99 tok/s | 49.96 tok/s | 0.92x | 181.52 ms |
| 16 | 44.62 tok/s | 44.54 tok/s | 1.00x | 1,272.40 ms |
| 32 | 49.24 tok/s | 46.67 tok/s | 1.05x | 2,426.48 ms |

Raw data: [`real_continuous_batching.csv`](../../results/real_continuous_batching.csv).
Chart: [`real_continuous_batching.png`](../../results/real_continuous_batching.png).

## Interpretation and next step

The implementation is correct but not yet a throughput win. At 32 requests it
reaches a modest 1.05x advantage. At lower concurrency, the continuous policy
loses to static batching because the current Hugging Face adapter processes
variable-length `past_key_values` independently instead of forming a true
batched attention operation. The next optimization is compatible-length
batching followed by direct paged-block attention.

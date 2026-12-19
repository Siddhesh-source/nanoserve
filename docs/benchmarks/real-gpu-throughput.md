# Real GPU Throughput: Continuous versus Static Batching

## Question

Does the integrated real-model path improve throughput when requests are
scheduled continuously on the local GPU?

## Workload and method

- Hardware: NVIDIA GeForce RTX 3050 A Laptop GPU
- CUDA: 11.8
- Dtype: fp16
- Batch size: 4
- New tokens: 32 per request
- Concurrency: 1, 4, 16, and 32
- Repetitions: 3 per concurrency level
- Policy order: randomized per repetition with seed 42
- Warmup: one CUDA/model forward pass before every timed policy run
- Timing: synchronized CUDA timing around each policy run
- Arrival time: all requests in a policy run share one enqueue timestamp
- Statistics: median throughput, 95% confidence half-width, request-level p95 TTFT
- Command: `python -m benchmarks.real_throughput --model hf-internal-testing/tiny-random-GPTNeoXForCausalLM --device cuda --max-new-tokens 32 --repetitions 3 --output-dir results`

TinyLlama weights were unavailable locally and the download did not progress.
The completed run therefore used the real locally available Hugging Face model
`hf-internal-testing/tiny-random-GPTNeoXForCausalLM`. This is genuine model
execution, but it is not a TinyLlama 1.1B result.

## Recorded result

| Requests | Continuous median | Static median | Speedup | Continuous p95 TTFT | Static p95 TTFT |
|---:|---:|---:|---:|---:|---:|
| 1 | 123.78 tok/s | 114.55 tok/s | 1.08x | 21.26 ms | 29.17 ms |
| 4 | 250.67 tok/s | 251.64 tok/s | 1.00x | 63.48 ms | 70.21 ms |
| 16 | 281.70 tok/s | 282.69 tok/s | 1.00x | 1,414.50 ms | 1,404.73 ms |
| 32 | 282.71 tok/s | 279.12 tok/s | 1.01x | 3,226.30 ms | 3,260.30 ms |

The 95% throughput confidence half-widths were 0.79/8.81, 68.78/34.98,
2.31/0.95, and 3.41/1.45 tok/s for continuous/static at 1/4/16/32
requests respectively. The 4-request continuous result has high variance, so
the median is more representative than the mean for this small three-trial
sample.

The command writes the raw summary, repeated-trial table, request-event table,
and chart to the local `results/` directory. Generated result files are
intentionally ignored by Git because they are hardware- and model-specific;
the table above records the committed interpretation of this run.

## Interpretation and next step

The backend now performs one padded Hugging Face decode forward pass for all
currently running requests, then compacts each returned KV tensor back to its
real sequence length. The shared enqueue timestamp makes static TTFT include
waiting behind earlier fixed groups, so its latency is comparable to the
continuous policy.

On this tiny random GPTNeoX model, continuous batching is effectively tied at
4 and 16 requests and is only 1.01x at 32 requests. That is an honest result:
the current implementation removes the per-request decode-forward bottleneck,
but it does not yet provide a large throughput gain. The 32-request p95 TTFT
is about 3.2 seconds for both policies, which identifies queueing and prompt
prefill as the next optimization targets. The benchmark still does not prove
direct paged-block attention because the Hugging Face model receives compacted
per-request KV tensors, with the paged cache used as an owned mirror.

This run is real GPU execution, but it is not a TinyLlama 1.1B result. The
TinyLlama weights were unavailable locally; the model identity above must be
kept with the numbers when they are cited.

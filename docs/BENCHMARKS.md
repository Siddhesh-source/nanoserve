# NanoServe Benchmarks

## Paged KV cache memory

Phase 2 measures reserved KV storage for variable-length batches at 1, 4, 16,
and 32 concurrent sequences. The naive layout reserves the maximum sequence
length for every sequence. The paged layout rounds each sequence independently
to the configured block size.

Run locally with:

```bash
python benchmarks/memory.py --output-dir results
```

The generated CSV contains raw comparison data and the PNG is the chart used
for the phase acceptance check. The benchmark is analytical, so it does not
allocate a multi-gigabyte model-shaped tensor merely to measure a known layout
formula.

## Integrated prefill/decode verification

The integrated scheduler exposes `median_ttft_ms`, `p95_ttft_ms`,
`p99_ttft_ms`, `median_queue_ms`, `batch_utilization`, and KV block counts via
`PrefillDecodeScheduler.metrics()`. The local GPU smoke path uses
`hf-internal-testing/tiny-random-GPTNeoXForCausalLM` on the RTX 3050. Its
measurements validate the scheduler/backend/cache path; production throughput
claims require the TinyLlama benchmark with a fixed workload and CUDA
synchronization.

## Real-model throughput

The real GPU benchmark runs the actual TinyLlama path:

```bash
python -m benchmarks.real_throughput --device cuda --output-dir results
```

It records real-model throughput, p95 TTFT, queue time, batch utilization, and
peak GPU memory for continuous and static policies at 1, 4, 16, and 32
requests. These results supersede the synthetic throughput numbers for claims
about model serving performance.

### Recorded local GPU result

TinyLlama weights were not present locally and the Hugging Face weight download
did not progress, so the first completed real-model run used the locally
available `hf-internal-testing/tiny-random-GPTNeoXForCausalLM` model. The run
used an RTX 3050, CUDA 11.8, fp16, four new tokens per request, batch size 4,
CUDA warmup, and synchronized timings:

| Requests | Continuous (tok/s) | Static (tok/s) | Speedup | Continuous p95 TTFT |
|---:|---:|---:|---:|---:|
| 1 | 29.75 | 45.59 | 0.65x | 88.38 ms |
| 4 | 45.99 | 49.96 | 0.92x | 181.52 ms |
| 16 | 44.62 | 44.54 | 1.00x | 1,272.40 ms |
| 32 | 49.24 | 46.67 | 1.05x | 2,426.48 ms |

This is a real model measurement, but not yet a serving win. The current
Hugging Face adapter processes variable-length past states independently, so it
does not yet exploit a fused batched attention kernel. At 32 requests it shows
a small throughput advantage, while queueing and TTFT rise as expected. The
TinyLlama run must be completed before making 1.1B-model performance claims.

## Continuous batching throughput

Run the deterministic uneven-length workload comparison:

```bash
python -m benchmarks.throughput --output-dir results
```

The recorded local run used Python 3.10, three timing repetitions, and a batch
size of 4:

| Concurrent requests | Continuous (tok/s) | Static (tok/s) | Speedup |
|---:|---:|---:|---:|
| 1 | 2,491.0 | 2,602.5 | 0.96x |
| 4 | 5,049.0 | 4,416.9 | 1.14x |
| 16 | 6,870.4 | 4,254.1 | 1.62x |
| 32 | 6,697.1 | 4,476.0 | 1.50x |

The single-request result is effectively parity because no slot can be refilled.
The 16- and 32-request results show the intended benefit for uneven request
lengths. These are synthetic scheduler-policy measurements, not TinyLlama or
RTX 3050 model-throughput claims. The integrated GPU smoke test separately
verifies the prefill/decode/cache path.

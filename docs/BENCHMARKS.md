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

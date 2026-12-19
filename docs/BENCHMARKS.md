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

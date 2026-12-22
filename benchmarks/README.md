# Benchmarks

This directory contains benchmark scripts for measuring NanoServe performance.

## Paged KV cache memory

Run the required 1, 4, 16, and 32 concurrent-sequence comparison locally:

```bash
python benchmarks/memory.py --output-dir results
```

This writes `results/paged_kv_memory.csv` and
`results/paged_kv_memory.png`. The benchmark samples variable sequence lengths
and compares padded contiguous allocation with fixed-size block allocation. It
reports reserved storage, not transient allocator fragmentation.

## Continuous batching throughput

Run the required 1, 4, 16, and 32 concurrent-request comparison:

```bash
python -m benchmarks.throughput --output-dir results
```

This writes `results/continuous_batching_throughput.csv` and
`results/continuous_batching_throughput.png`. The benchmark uses the same
deterministic uneven-length workload for both policies. Static batching waits
for the slowest request in each fixed group; continuous batching refills a slot
after a request completes. The model callback is synthetic CPU work, so these
numbers measure scheduler policy and are not model or GPU throughput claims.

## Real-model throughput

Run the actual TinyLlama GPU comparison on the local CUDA device:

```bash
python -m benchmarks.real_throughput --device cuda --output-dir results
```

This loads `TinyLlama/TinyLlama-1.1B-Chat-v1.0`, runs the real prefill/decode
backend and paged cache, synchronizes CUDA timing, and records throughput,
TTFT, queue time, batch utilization, and peak GPU memory. It is intentionally
separate from the synthetic scheduler-policy benchmark.

The real benchmark performs three randomized repetitions per concurrency level
by default, warms up before each timed policy run, gives both policies the same
request arrival timestamp, and writes three evidence tables: summary CSV,
trial CSV, and request-event CSV. The summary chart uses median throughput with
95% confidence half-widths. Treat model identity, dtype, GPU, and token length
as part of every cited result.

If TinyLlama weights are unavailable, use the locally cached real test model
to validate the path:

```bash
python -m benchmarks.real_throughput \
  --model hf-internal-testing/tiny-random-GPTNeoXForCausalLM \
  --device cuda --max-new-tokens 4 --output-dir results
```

## Running Benchmarks

### Prefix KV-cache prompt work

Run the deterministic scheduler/cache comparison:

```bash
python -m benchmarks.prefix_cache --output-dir results
```

This compares cold prompts with repeated prompts sharing a complete KV prefix
at 1, 4, 16, and 32 sequences. It measures backend prefill tokens, not model
TTFT. See [`docs/benchmarks/prefix-cache.md`](../docs/benchmarks/prefix-cache.md)
for the evidence boundary and interpretation.

For serving-level evidence on the local GPU, run:

```bash
python -m benchmarks.prefix_cache_real --device cuda --output-dir results
```

This loads the real model, seeds a shared prefix, and compares cold/warm TTFT
and prefill work. Run multiple repetitions for a stable performance claim.

### Direct paged attention

Run the Phase 6 reference comparison on the local GPU:

```bash
python -m benchmarks.paged_attention --device cuda --output-dir results
```

The benchmark is intentionally classified as a tensor-level microbenchmark.
It validates the block-addressed attention representation and exposes the
cost of the readable row-wise reference implementation; it is not a claim
about full model serving throughput. See
[`docs/benchmarks/direct-paged-attention.md`](../docs/benchmarks/direct-paged-attention.md)
for the recorded RTX 3050 result and limitations.

```bash
# Run all benchmarks
make benchmark

# Or individually
python benchmarks/run_all.py
python benchmarks/correctness.py
python benchmarks/throughput.py
python benchmarks/memory.py
python benchmarks/compare_vllm.py
```

## Benchmark Suite

### 1. Correctness (`correctness.py`)
- Compares outputs token-by-token with Hugging Face
- Tests 100+ diverse prompts
- Target: 100% match

### 2. Throughput (`throughput.py`)
- Measures tokens/second at varying concurrent users (1, 2, 4, 8, 16, 32)
- Compares continuous vs static batching
- Charts throughput scaling

### 3. Latency (`latency.py`)
- Time to first token (TTFT)
- Per-token latency
- p50, p95, p99 distributions

### 4. Memory (`memory.py`)
- GPU memory usage per sequence
- Paged cache vs naive comparison
- Memory efficiency ratio

### 5. Prefix Caching (`prefix_cache.py`)
- TTFT with/without prefix caching
- Hit rate on shared prompts
- Memory reuse efficiency

### 6. Speculative Decoding (`speculative.py`)
- Acceptance rate by draft model
- Speed-up factor
- Quality verification
- Requires target and draft models with identical tokenizers and vocabulary.
- Greedy exactness is validated token-for-token against target-only generation;
  stochastic runs use probability-ratio acceptance and require distributional,
  not identical-seed, validation.

### 7. Scheduler Speculative Decoding (`speculative_scheduler.py`)
- Runs normal and scheduler-integrated paths at 1, 4, 16, and 32 concurrent
  requests.
- When a draft model is supplied, reports both `speculative_legacy` (the
  previous re-prefill commit) and `speculative_direct` (direct verified-KV
  commit) under the same workload.
- Reports throughput, TTFT, inter-token latency, batch utilization, acceptance,
  fallback count, and GPU memory.
- Requires a target/draft pair with identical tokenizers for speculative rows;
  omit `--draft-model` to generate only the normal baseline.

### 9. Fused Paged Attention (`paged_attention.py`)
- Runs row-wise reference, vectorized SDPA, compact dense, and Triton timing
  columns at batch sizes 1, 4, 16, and 32.
- The Triton column is emitted only on a CUDA device and requires the optional
  Linux Triton dependency.
- This is a tensor microbenchmark, not end-to-end model serving throughput.

### 10. Chunked Prefill Policies (`chunked_prefill.py`)
- Compares insertion-order, fair round-robin, and adaptive chunk allocation on a mixed
  long-prompt/short-prompt workload.
- The adaptive policy sweeps short-request thresholds of default, 4, 8, and 16
  tokens so latency/throughput trade-offs are visible.
- Reports p95 TTFT, p95 inter-token latency, prefill wait steps, and scheduler
  chunk counts.
- This isolates scheduler policy; it is not a GPU throughput benchmark.
- Use `python -m benchmarks.chunked_prefill_real --device cuda` for the
  synchronized Hugging Face CUDA integration comparison.

### 11. SLO-Adaptive Prefill (`slo_prefill.py`)
- Compares insertion, fair, adaptive, and `slo_adaptive` policies at 1, 4, 16,
  and 32 concurrent mixed-length requests.
- Reports TTFT percentiles, queue time, inter-token latency, prefill wait,
  batch utilization, and memory.
- `slo_prefill_real.py` repeats the matrix with TinyLlama on synchronized CUDA.

### 12. Weight-only Quantization and Fused GEMM (`quantization.py`)

- Compares floating-point and portable per-output-channel int8 weights.
- Reports whole-model storage, fixed calibration perplexity, median forward
  latency, and forward throughput.
- Compares the reference path with the opt-in CUDA int8 GEMM path.
- Includes the optional bitsandbytes backend when installed with the
  `quantization` extra.
- The fused path is guarded for at least 32 rows and is not a speedup claim
  until it beats fp16 on the target serving workload.
- `quantization_batch.py` measures aggregate and per-sequence scaling at batch
  sizes 1, 4, and 16; it is a prefill proxy, not scheduler throughput.
- `quantization_scheduler.py` runs the same variants through the real scheduler
  and paged KV cache, reporting TTFT, inter-token latency, throughput, memory,
  and cleanup state.

### 13. Quantized Serving Stress (`quantization_serving_stress.py`)

- Replays staggered four-request arrival waves at concurrency 4 and 16.
- Cancels requests during generation and verifies zero live requests and zero
  allocated/logical KV state after cleanup.
- Compares fp16, portable int8, native CUDA int8 GEMM, and bitsandbytes through
  the real scheduler and backend.
- Reports throughput, completed/cancelled counts, p95 TTFT, p95 inter-token
  latency, batch utilization, peak GPU memory, and cleanup status.
- Uses a bounded drain guard and prints case progress so a malformed replay
  fails diagnostically rather than hanging silently.
- `--profile-stages` adds synchronized prefill/decode attribution; those rows
  are diagnostic and must not be compared as throughput measurements.
- `--decode-path direct_llama` enables the already-tested direct path for an
  explicit comparison; the generic path remains the default.

### 8. vLLM Comparison (`compare_vllm.py`)
- Runs NanoServe and optional vLLM in isolated child processes.
- Uses the same deterministic prompt set, dtype, output limit, concurrency, and
  repetitions for both backends.
- Writes raw CSV, JSON summary, and throughput chart.
- NanoServe reports scheduler TTFT/inter-token latency and paged-cache cleanup.
- vLLM offline generation reports completed-output throughput; TTFT is left
  null because the offline API does not expose token arrival timestamps.
- vLLM is intentionally not a core dependency and must run in Linux CUDA.

## Results

All results are saved to `../results/` with timestamps:
- `correctness_YYYY-MM-DD.txt`
- `throughput_YYYY-MM-DD.png`
- `latency_YYYY-MM-DD.png`
- `memory_YYYY-MM-DD.png`
- `vllm_comparison_YYYY-MM-DD.json`

## Reproducibility

Each benchmark script:
- Sets fixed random seeds
- Logs hardware information
- Records library versions
- Saves raw data alongside charts

Rerun with:
```bash
python benchmarks/run_all.py --seed 42 --output results/
```

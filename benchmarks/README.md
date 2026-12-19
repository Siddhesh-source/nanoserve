# Benchmarks

## Paged KV cache memory

Run the required 1, 4, 16, and 32 concurrent-sequence comparison locally:

```bash
python benchmarks/memory.py --output-dir results
```

This writes `results/paged_kv_memory.csv` and
`results/paged_kv_memory.png`. The benchmark samples variable sequence lengths
and compares padded contiguous allocation with fixed-size block allocation. It
reports reserved storage, not transient allocator fragmentation.

This directory contains benchmark scripts for measuring NanoServe performance.

## Running Benchmarks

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

### 7. vLLM Comparison (`compare_vllm.py`)
- Head-to-head on same GPU
- Same model, batch size, sequence length
- Gap analysis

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

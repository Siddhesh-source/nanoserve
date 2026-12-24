# NanoServe Benchmark Index

NanoServe documents benchmark results by evidence type. Every benchmark page
states what it measures, how it was run, what the numbers mean, and what the
numbers do not prove.

## Results map

| Category | Benchmark | Evidence | Documentation |
|---|---|---|---|
| Correctness | Hugging Face token and logits comparison | 50+ prompts, single-token, multi-token, batch, and logits checks | [Correctness](benchmarks/correctness.md) |
| Memory | Paged KV versus naive storage | 1/4/16/32 sequences, deterministic memory model | [Paged KV cache](benchmarks/paged-kv-cache.md) |
| Scheduler policy | Synthetic continuous versus static batching | 1/4/16/32 uneven-length workloads | [Scheduler policy](benchmarks/continuous-batching-policy.md) |
| Real model | GPU continuous versus static batching | RTX 3050, CUDA, real Hugging Face model | [Real GPU throughput](benchmarks/real-gpu-throughput.md) |
| Integration | Prefill/decode/cache smoke path | Real CUDA model execution and cleanup checks | [Integrated inference](benchmarks/integrated-inference.md) |
| Cache authority | Paged-cache-backed model KV reconstruction | Mixed-length lifecycle and real CUDA smoke | [Authoritative paged KV](benchmarks/authoritative-paged-kv.md) |
| Attention kernel | Direct paged versus compact reference attention | Fixed-seed tensor microbenchmark at 1/4/16/32 rows | [Direct paged attention](benchmarks/direct-paged-attention.md) |
| Prefix cache policy | Cold versus repeated-prefix prefill work | Scheduler/cache counting backend at 1/4/16/32 sequences | [Prefix KV cache](benchmarks/prefix-cache.md) |
| Prefix cache optimization | Lookup, cumulative reuse, eviction, and telemetry regression | Exact cache lifecycle tests plus policy benchmark | [Prefix-cache optimization](benchmarks/prefix-cache-optimization.md) |
| Direct Llama decode | Opt-in paged Llama path versus generic backend | TinyLlama 1.1B, RTX 3050, correctness and TTFT comparison | [Direct Llama phase](phase-9-direct-llama.md) |
| Vectorized paged attention | Row-wise reference versus batched SDPA staging | Fixed-seed tensor benchmark at 1/4/16/32 rows | [Phase 10 report](phase-10-vectorized-paged-attention.md) |
| Fused paged attention | Row-wise, vectorized SDPA, and opt-in Triton kernel | CUDA parity and synchronized batch 1/4/16/32 microbenchmark | [Fused paged attention](benchmarks/fused-paged-attention.md) |
| Chunked prefill policies | Insertion, fair round-robin, and workload-aware adaptive thresholds | Mixed long/short workload with bounded scheduler budget plus TinyLlama RTX 3050 threshold sweep | [Adaptive chunked prefill](benchmarks/chunked-prefill.md) |
| SLO-adaptive prefill | Dynamic insertion versus short-request isolation under pressure | TinyLlama 1/4/16/32 concurrency matrix on RTX 3050 | [SLO-adaptive prefill](benchmarks/slo-adaptive-prefill.md) |
| Weight quantization and int8 backends | Floating point, portable int8, native CUDA int8 GEMM, bitsandbytes, and batch scaling | TinyLlama quality, storage, latency, and prefill-proxy throughput on RTX 3050 | [Weight quantization](benchmarks/weight-quantization.md) |
| Scheduler-integrated quantization | Quantized backends through scheduler, paged KV, and decode lifecycle | TinyLlama concurrency 1/4/16 with TTFT, inter-token latency, throughput, memory, and cleanup | [Scheduler quantization](benchmarks/quantization-scheduler.md) |
| Quantized serving stress | Staggered arrivals, mid-generation cancellation, long-output control, and cleanup | TinyLlama RTX 3050 at concurrency 4/16 across four backends | [Quantized serving stress](benchmarks/quantization-serving-stress.md) |
| Quantized optimization gate | Stage attribution and rejected decode optimizations | RTX 3050 synchronized stage profile plus direct decode and weight-cache comparisons | [Quantized optimization gate](benchmarks/quantization-optimization-gate.md) |
| vLLM comparison | Isolated NanoServe versus vLLM workload harness | Same TinyLlama prompts, dtype, output limit, concurrency, repetitions, CSV/JSON/chart | [vLLM comparison](benchmarks/vllm-comparison.md) |
| Decode mask construction | Vectorized versus row-loop attention-mask setup | CPU microbenchmark at batch 1/4/16/32 with exact tensor equality checks | [Decode mask](benchmarks/decode-mask.md) |
| Retained model KV capacity | Long-context duplicate-KV footprint and serving trade-off | TinyLlama, RTX 3050, 128-token prompts, 32-token output, 1/4/16/32 concurrency | [Retained KV capacity](benchmarks/retained-kv-capacity.md) |
| Retained KV admission pressure | Unbounded, worst-case, and incremental retained-past reservation | TinyLlama scheduler path, budget ledger, waiting pressure, mirror eviction, cleanup, CPU smoke and GPU-ready command | [Retained KV admission](benchmarks/retained-kv-admission.md) |
| Research-led retained-KV arena | Per-request versus shared indexed retained-KV appends | CPU cache-movement crossover at batch 1/4/16/32 plus lifecycle tests; end-to-end GPU promotion is intentionally pending | [Append-only retained model KV](benchmarks/append-model-past.md) |
| Speculative decoding | Target-only versus draft-propose/target-verify greedy generation | Compatible real models, exact output comparison, acceptance and forward counts | [Phase 11 report](phase-11-speculative-decoding.md) |
| Scheduler speculative decoding | Normal versus legacy/direct scheduler-integrated speculation | Real model at 1/4/16/32 concurrent requests with lifecycle, cache, and commit-path metrics | [Phase 12 report](phase-12-scheduler-speculative.md) |

## Reproduction commands

```bash
# Correctness and unit coverage
python -m pytest tests/ -q

# Paged KV memory comparison
python benchmarks/memory.py --output-dir results

# Synthetic scheduler-policy comparison
python -m benchmarks.throughput --output-dir results

# Real Hugging Face GPU comparison
python -m benchmarks.real_throughput --device cuda --output-dir results

# Direct paged-attention microbenchmark
python -m benchmarks.paged_attention --device cuda --output-dir results

# Prefix-cache prompt-work comparison
python -m benchmarks.prefix_cache --output-dir results

# Prefix-cache lookup scaling
python -m benchmarks.prefix_cache_optimization --output-dir results

# Real-model cold versus warm TTFT (local RTX 3050)
python -m benchmarks.prefix_cache_real --device cuda --output-dir results

# Scheduler-integrated speculative decoding
python -m benchmarks.speculative_scheduler \
  --target-model <target> --draft-model <compatible-draft> \
  --device cuda --dtype float16 --warmups 1 --repetitions 3 \
  --output results/speculative_scheduler.csv

# Portable weight-only quantization
python -m benchmarks.quantization --device cuda \
  --sequence-length 128 --warmups 1 --repetitions 3 \
  --output results/quantization.csv

# Quantized serving lifecycle stress (RTX 3050)
python -m benchmarks.quantization_serving_stress \
  --warmups 1 --repetitions 3 --concurrencies 4,16 \
  --max-new-tokens 8 --output results/quantization_serving_stress.csv

# Fixed-budget retained model-KV admission (RTX 3050)
python -m benchmarks.retained_kv_admission \
  --device cuda --prompt-tokens 128 --max-new-tokens 32 \
  --concurrencies 1,4,16,32 --budget-slots 4 \
  --warmups 1 --repetitions 3 --output results/retained_kv_admission

# Shared retained-KV arena microbenchmark (cache movement only)
python -m benchmarks.retained_kv_arena \
  --batch-sizes 1 4 16 32 --warmup 2 --repetitions 10
```

## Interpretation rule

Synthetic results explain algorithm behavior. Real-model results support model
serving claims. GPU smoke results prove execution and cleanup, not throughput.
No result is generalized beyond the workload, model, hardware, and timing
method documented on its benchmark page.

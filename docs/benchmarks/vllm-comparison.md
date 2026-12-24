# NanoServe versus vLLM comparison

## Purpose

This benchmark compares NanoServe and vLLM on the same TinyLlama model, prompt
set, dtype, output limit, concurrency matrix, and repetition count. Each
backend runs in a separate child process so CUDA allocators and model state do
not contaminate the other backend.

The benchmark is optional. vLLM is not a NanoServe runtime dependency and is
not installed on the Windows RTX 3050 development machine. The vLLM half must
run in a Linux CUDA environment such as the project's Kaggle T4 environment.

## Reproduction

NanoServe local smoke run:

```powershell
$env:PYTHONPATH = (Get-Location).Path
py -3.10 -m benchmarks.compare_vllm `
  --backends nanoserve --concurrencies 1,4,16 `
  --warmups 1 --repetitions 3 --max-new-tokens 8 `
  --output results/vllm_comparison
```

Linux CUDA comparison environment:

```bash
pip install vllm
export PYTHONPATH="$PWD"
python -m benchmarks.compare_vllm \
  --backends nanoserve,vllm \
  --concurrencies 1,4,16,32 \
  --warmups 1 --repetitions 3 --max-new-tokens 8 \
  --output results/vllm_comparison
```

The exact vLLM release, CUDA version, GPU, driver, and model revision must be
recorded with the generated JSON before interpreting a gap. The script writes
CSV, JSON, and a throughput PNG with the same stem.

## Failure diagnostics

Each isolated backend child prints a `NANOSERVE_BENCHMARK_RUNTIME` JSON line to
stderr before loading the model. It contains only non-secret environment facts:
Python executable/version, platform, Torch/Transformers/vLLM versions, CUDA
availability, GPU name, and workload parameters. If a child exits unsuccessfully,
the parent preserves that runtime line, the full child traceback, stdout, stderr,
exit status, and command. This makes dependency, CUDA, model-loading, and
benchmark-code failures distinguishable from a queue or allocation failure.

The parent bounds captured diagnostics at 12,000 characters and keeps the tail
when a dependency emits excessive output. This prevents a failed run from
flooding notebook logs while retaining the exception that identifies the root
cause.

NanoServe's backend adapts its legacy tuple cache to the installed Transformers
cache contract. This preserves the tested 4.41.2 path and supports newer Llama
releases that require a `Cache` object with `get_query_offset`. The Kaggle
NanoServe-only smoke stage does not install vLLM or downgrade Transformers: the
base image is Python 3.13, where the old `tokenizers` wheel required by 4.41.2
has no compatible binary and would trigger a source build.

## Metrics and limitations

NanoServe reports scheduler event p95 TTFT, p95 inter-token latency, generated
tokens per second, peak allocated CUDA memory, and paged-cache cleanup. The
comparison now also samples driver-level process memory through NVML, including
discoverable descendant worker processes. The result is stored as
`peak_process_gpu_memory_mb` with `process_memory_source` metadata. If NVML
hides process usage or is unavailable, the value is `null`, never fabricated as
zero.

The vLLM adapter uses the official offline `LLM.generate` API, which exposes
completed outputs but not token arrival timestamps. Therefore vLLM TTFT and
inter-token fields remain deliberately `null`, not estimated.

Throughput is comparable only when prompt text, generation limit, dtype, model
revision, concurrency, warmup, and repetitions match. Peak memory is reported
as allocated CUDA memory and can differ from a backend's reserved or custom
allocator footprint. It is a diagnostic comparison, not a universal ranking.

## Local RTX 3050 smoke evidence

The NanoServe-only smoke run completed with cleanup checks passing:

| Concurrency | Prompt tokens | Generated tokens | Throughput | p95 TTFT | Peak memory | Cleanup |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 16 | 4 | 1.68 tok/s | 2,268 ms | 2,112.7 MB | pass |
| 4 | 58 | 16 | 31.57 tok/s | 269 ms | 2,118.5 MB | pass |

These are a local NanoServe smoke run with zero warmups and one repetition,
not a NanoServe-versus-vLLM result.

## Kaggle T4 comparison evidence

The full matrix completed successfully on 2026-12-23 with TinyLlama 1.1B,
Python 3.13.16, Torch 2.14.0, Transformers 5.20.2, vLLM 0.35.0, CUDA 13.0,
and a Tesla T4. It used one warmup and three measured repetitions per cell;
the table reports medians across those repetitions.

| Concurrent requests | NanoServe tok/s | vLLM tok/s | NanoServe / vLLM | NanoServe p95 TTFT | NanoServe p95 inter-token | NanoServe peak MB | Cleanup |
|---:|---:|---:|---:|---:|---:|---:|:---:|
| 1 | 25.47 | 36.79 | 69.2% | 75.20 ms | 35.61 ms | 2,110.9 | pass |
| 4 | 48.10 | 139.18 | 34.6% | 221.69 ms | 65.14 ms | 2,118.1 | pass |
| 16 | 82.87 | 308.79 | 26.8% | 470.97 ms | 156.02 ms | 2,145.3 | pass |
| 32 | 95.89 | 428.43 | 22.4% | 786.09 ms | 273.89 ms | 2,182.7 | pass |

Interpretation: NanoServe reached 69.2% of vLLM throughput at one request,
falling to 22.4% at 32 concurrent requests. NanoServe throughput still scaled
3.76x from concurrency 1 to 32, but vLLM scaled 11.64x, so the gap is primarily
in batching efficiency and serving overhead under concurrency rather than model
loading. NanoServe cleanup passed in every measured row.

The vLLM rows report `null` TTFT and inter-token latency because the offline
`LLM.generate` API does not expose token-arrival timestamps. The historical
`peak_gpu_memory_mb` Torch field was `0.0 MB` for vLLM because its allocator was
not visible through `max_memory_allocated()`; that value is invalid and is
excluded from interpretation. The new process-level field is the memory
comparison field when its source is `NVML process tree`.

The Kaggle install emitted dependency-conflict warnings because vLLM upgraded
the preinstalled environment to its supported Torch stack. Both backends ran
in that same environment, so throughput is comparable for this run, but the
result is not a claim about NanoServe's pinned production dependency matrix.

## Phase 19 CUDA rerun: vectorized decode mask

The Phase 19 optimization was rerun on a Kaggle Tesla T4 using the same model,
prompt generator, output limit, warmup count, repetitions, and retained-past
option. The run used Python 3.13.16, Torch 2.14.0, Transformers 5.20.2,
vLLM 0.35.0, and CUDA 13.0. Medians across three repetitions were:

| Concurrent requests | NanoServe tok/s | vLLM tok/s | NanoServe / vLLM | NanoServe p95 TTFT | NanoServe p95 inter-token | NanoServe process peak MiB | Cleanup |
|---:|---:|---:|---:|---:|---:|---:|:---:|
| 1 | 29.50 | 39.79 | 74.1% | 69.99 ms | 30.84 ms | 2,342 | pass |
| 4 | 59.80 | 131.30 | 45.5% | 199.30 ms | 52.35 ms | 2,346 | pass |
| 16 | 118.48 | 329.60 | 35.9% | 400.99 ms | 98.28 ms | 2,384 | pass |
| 32 | 138.42 | 433.53 | 31.9% | 676.33 ms | 170.55 ms | 2,420 | pass |

Interpretation: the mask optimization is correct but does not materially move
end-to-end serving throughput. The single-request ratio exceeds the target,
but concurrency 4/16/32 remains below 50%. The dominant remaining issue is
therefore model batching/decode execution and cache/backend overhead, not mask
construction. This is a no-go for promoting the global target and a concrete
signal to profile the next serving stage.

## Optimization gate: retained model KV state

The baseline exposed repeated paged-cache reconstruction and Transformers cache
conversion on every generic decode step. The safe optimization retains an
execution-local model-past mirror per request while keeping the paged cache
authoritative. It is enabled with `--reuse-model-past` and remains opt-in
because it duplicates model KV residency.

The controlled rerun used the same model, prompts, T4, dtype, concurrency
matrix, warmup, repetitions, and output limit as the baseline. Values are
medians across the three measured repetitions:

| Concurrent requests | Baseline NanoServe tok/s | Retained-past tok/s | Change | vLLM tok/s | Retained-past / vLLM | p95 TTFT | Peak MB | Cleanup |
|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 1 | 25.47 | 29.60 | +16.2% | 36.83 | 80.4% | 68.20 ms | 2,110.9 | pass |
| 4 | 48.10 | 60.64 | +26.1% | 135.11 | 44.9% | 198.90 ms | 2,118.1 | pass |
| 16 | 82.87 | 118.06 | +42.5% | 307.99 | 38.3% | 401.70 ms | 2,145.4 | pass |
| 32 | 95.89 | 140.10 | +46.1% | 425.21 | 32.9% | 669.60 ms | 2,183.0 | pass |

NanoServe scaling improved from 3.76x to 4.73x between concurrency 1 and 32.
This confirms cache reconstruction was a material part of the high-concurrency
overhead, but it does not close the batching/kernel gap to vLLM. The retained
path is therefore promoted as an opt-in generic-backend optimization, not as a
default serving policy.

Peak Torch-allocated memory was effectively unchanged for this short,
eight-token workload, but that is not a capacity proof: the retained mirror
duplicates model KV tensors, and vLLM's allocator remains invisible to Torch's
memory counter. The long-context capacity trade-off is documented separately;
 the allocator-aware memory gate is now closed by the NVML evidence below.

The raw optimized artifacts were generated by the same harness with:

```bash
python -m benchmarks.compare_vllm \
  --backends nanoserve,vllm --concurrencies 1,4,16,32 \
  --warmups 1 --repetitions 3 --max-new-tokens 8 \
  --reuse-model-past --output results/vllm_comparison_reuse
```

## Allocator-aware memory measurement gate

`benchmarks/compare_vllm.py` now has a driver-level sampler based on NVML. It
polls the benchmark process and its discoverable descendants during each timed
cell, which covers vLLM's worker process rather than relying on Torch's
allocator counters. Windows NVML on the development machine returns process
IDs with `usedGpuMemory=None`, so the local probe correctly reports memory as
unavailable. The Linux Kaggle validation returned non-null values for both
backends in all measured rows:

| Concurrent requests | NanoServe process peak MiB | vLLM process peak MiB | Source |
|---:|---:|---:|:---|
| 1 | 2,342 | 12,496 | NVML process tree |
| 4 | 2,346 | 12,496 | NVML process tree |
| 16 | 2,384 | 12,498 | NVML process tree |
| 32 | 2,420 | 12,498 | NVML process tree |

This is process-level GPU residency, including model weights and allocator
reservations, not per-request KV memory. vLLM's nearly constant 12.5 GiB is
consistent with its configured allocator reservation on the T4 and must not be
read as the incremental cost of one request. The old Torch vLLM field remains
0.0 MB and is excluded from interpretation.

The allocator-aware blocker is resolved for this benchmark environment. Future
comparisons should retain the NVML field and keep the null-on-unavailable rule.

## Phase 20 stage attribution

The remaining gap is now measured with opt-in synchronized backend stage timing.
`--profile-stages` records elapsed CUDA-synchronized time for the NanoServe
backend's prefill, cache reconstruction, decode forward, sampling, and cache
write stages. Synchronization is disabled unless this flag is supplied, so the
normal benchmark path does not pay profiling overhead. The instrumentation uses
the backend's actual device, which keeps CPU tests valid even on hosts where a
CUDA runtime is installed but the model is on CPU.

The Kaggle runner enables this flag for the Phase 20 matrix and writes
`results/vllm_comparison_phase20.{csv,json,png}`. The stage totals are diagnostic
for NanoServe only; vLLM's offline `LLM.generate` path remains aggregate-only.
The next optimization decision will be based on the largest synchronized stage,
then revalidated with the same 1/4/16/32 matrix and cleanup assertions.

## Phase 20 CUDA stage attribution result

The Phase 20 Kaggle run completed on the same Tesla T4/TinyLlama environment
with one warmup and three measured repetitions:

| Concurrent requests | NanoServe tok/s | vLLM tok/s | NanoServe / vLLM | Prefill ms | Reconstruction ms | Decode forward ms | Sampling ms | Cache write ms | Cleanup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 1 | 29.19 | 47.27 | 61.8% | 38.57 | 2.21 | 187.29 | 1.09 | 25.04 | pass |
| 4 | 59.51 | 146.10 | 40.7% | 152.02 | 8.83 | 230.22 | 1.80 | 100.04 | pass |
| 16 | 118.72 | 324.56 | 36.6% | 289.10 | 30.76 | 228.42 | 4.52 | 405.62 | pass |
| 32 | 141.48 | 442.28 | 32.0% | 471.75 | 59.60 | 232.56 | 8.33 | 814.47 | pass |

Cache writes grow from 25.04 ms to 814.47 ms and become the largest measured
backend stage at high concurrency. Decode forward remains comparatively flat
at 187-233 ms. The next optimization target is therefore `_compact_past` and
`_write_new_kv`, including per-request tensor materialization and block writes.
These synchronized stage values are diagnostic; throughput ratios come from
the same controlled real-model run. The 50% high-concurrency target remains
open.

## Phase 22 CUDA result: append-only retained model past

The append-only experiment used the same TinyLlama/T4 matrix with
`--append-model-past`. It preallocated retained KV capacity and appended each
new token in place:

| Concurrent requests | NanoServe tok/s | vLLM tok/s | NanoServe / vLLM | Compaction ms | Cache write ms | Cleanup |
|---:|---:|---:|---:|---:|---:|:---:|
| 1 | 27.07 | 42.11 | 64.3% | 7.66 | 30.57 | pass |
| 4 | 62.19 | 140.09 | 44.4% | 28.30 | 30.83 | pass |
| 16 | 136.73 | 306.24 | 44.6% | 120.94 | 32.49 | pass |
| 32 | 168.87 | 405.62 | 41.6% | 225.92 | 37.00 | pass |

Decision: no-go for promotion. The path preserved cleanup but did not improve
integrated throughput and was below Phase 21 at every high-concurrency point.
It remains an explicit opt-in experiment, not a default policy.

## Phase 21 CUDA result: batched paged-KV writes

The Phase 21 Kaggle run used the same TinyLlama/T4 matrix, retained model past,
one warmup, and three measured repetitions. Medians were:

| Concurrent requests | NanoServe tok/s | vLLM tok/s | NanoServe / vLLM | Cache compaction ms | Cache write ms | Cleanup |
|---:|---:|---:|---:|---:|---:|:---:|
| 1 | 28.10 | 45.72 | 61.5% | 7.78 | 28.03 | pass |
| 4 | 66.05 | 151.47 | 43.6% | 33.21 | 29.44 | pass |
| 16 | 153.78 | 318.71 | 48.2% | 134.84 | 32.46 | pass |
| 32 | 198.79 | 400.77 | 49.6% | 268.01 | 35.35 | pass |

The batched page write reduced the concurrency-32 cache-write stage from
814.47 ms to 35.35 ms. The remaining high-concurrency cost is retained
model-past compaction, which grows to 268.01 ms. The 50% target remains open:
concurrency 4, 16, and 32 are still below the threshold.

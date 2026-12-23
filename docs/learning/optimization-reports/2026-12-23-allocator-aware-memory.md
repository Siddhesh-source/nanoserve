# Optimization gate: allocator-aware vLLM memory

## Target

Replace the invalid vLLM `torch.cuda.max_memory_allocated()` value with a
backend-neutral process-level GPU memory measurement that includes vLLM worker
processes and never converts missing data into zero.

## Root cause

vLLM uses a custom memory manager, so Torch's per-process allocator counter
does not see the memory reserved by vLLM. The old comparison therefore emitted
`0.0 MB`, which could not support a memory comparison.

## Implemented strategy

- Added optional NVML driver accounting in `benchmarks/compare_vllm.py`.
- Added descendant PID discovery through optional `psutil`.
- Added a timed sampler that records peak process-tree memory per cell.
- Added `peak_process_gpu_memory_mb` and `process_memory_source` to rows.
- Preserved Torch allocator memory as a secondary diagnostic field.
- Added tests for valid peaks, missing NVML, hidden usage bytes, and process
  root inclusion.

## Local evidence

Windows RTX 3050 NVML exposed process IDs but returned `usedGpuMemory=None`.
The sampler correctly returned `null`, proving the implementation does not
fabricate a zero. Full local verification passed: 234 tests, 8 skipped, and
90.16% coverage.

## Promotion gate

The Linux Kaggle comparison returned non-null
`peak_process_gpu_memory_mb` for both backends with
`process_memory_source=NVML process tree`:

| Concurrent | NanoServe MiB | vLLM MiB |
|---:|---:|---:|
| 1 | 2,342 | 12,496 |
| 4 | 2,346 | 12,496 |
| 16 | 2,384 | 12,498 |
| 32 | 2,420 | 12,498 |

The blocker is resolved for the Kaggle T4 comparison. These are process-level
GPU residency values, including allocator reservations. vLLM's near-constant
12.5 GiB is not an incremental per-request KV measurement and is documented
with that limitation.

**Promotion decision: PASS.** Keep the NVML field as the comparison memory
metric and retain null-on-unavailable behavior on platforms such as Windows.

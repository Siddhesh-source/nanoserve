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

The Linux Kaggle comparison must return non-null `peak_process_gpu_memory_mb`
for both backends with `process_memory_source=NVML process tree`. The run is
currently queued. Until it completes, the allocator-aware blocker remains open
and no memory-efficiency claim is promoted.

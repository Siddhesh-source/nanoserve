# Critic report: allocator-aware comparison memory

## Scope

Reviewed the NVML process sampler in `benchmarks/compare_vllm.py`, its tests,
the NanoServe/vLLM row schema, and local Windows CUDA behavior.

## Findings

- The sampler uses driver-level process accounting rather than Torch allocator
  counters, so it can observe custom allocators.
- It includes the current process and discoverable descendant PIDs, covering
  vLLM worker processes when `psutil` can enumerate them.
- Sampling runs during each timed cell and records the source explicitly.
- NVML records with `usedGpuMemory=None` are treated as unavailable, not zero.
  This was confirmed on the local Windows RTX 3050.
- The Linux Kaggle run returned non-null values for every NanoServe and vLLM
  row, with `process_memory_source=NVML process tree`.

## Verification

- Focused comparison tests: 9 passed.
- Full local suite: 234 passed, 8 skipped, 90.16% coverage.
- Black and flake8 passed.
- Local CUDA probe correctly returned `available=false` and `peak_mb=null`
  under Windows NVML's hidden per-process usage.
- Kaggle T4 matrix: NanoServe process peak 2,342-2,420 MiB; vLLM process peak
  12,496-12,498 MiB; all four concurrency levels had valid NVML sources.

## Verdict

**PASS.** The measurement path is safe, locally tested, and validated on Linux
Kaggle for both backends. The reported values are process-level residency,
including allocator reservations, not incremental per-request KV cost.

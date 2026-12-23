# Optimization gate: vLLM comparison

## Engineering decision

Use an isolated optional benchmark rather than installing vLLM into the
Windows development environment or adding it to NanoServe's runtime
dependencies. A head-to-head result is only useful when both engines run on the
same Linux CUDA stack with the same model and workload.

## Implemented

- `benchmarks/compare_vllm.py` runs NanoServe and vLLM in separate processes.
- The harness emits CSV, JSON, and throughput chart artifacts.
- vLLM absence produces an actionable error only when its backend is selected.
- NanoServe smoke execution was verified locally at concurrency 1 and 4.
- Unit tests cover argument validation and deterministic workload generation.
- The Kaggle T4 matrix completed at concurrency 1/4/16/32 with three measured
  repetitions after one warmup.

## No premature optimization

The matrix identifies a real throughput gap without proving its exact source:
NanoServe reaches 69.2% of vLLM at concurrency 1 and 22.4% at concurrency 32.
NanoServe scales 3.76x across that range, while vLLM scales 11.64x. This selects
high-concurrency batching/decode profiling as the next experiment. It does not
justify optimizing memory because vLLM's Torch memory counter reported 0 MB.

## Promotion status

**PROMOTE WITH FOLLOW-UP.** The comparative phase is complete: generated rows,
environment metadata, and chart artifacts were reviewed. The follow-up is a
profile-attributed optimization phase, not an unmeasured claim of parity.

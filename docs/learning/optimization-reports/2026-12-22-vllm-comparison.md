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

## No premature optimization

No NanoServe code was changed based on an unmeasured vLLM gap. The next
optimization must be selected after the Linux CUDA matrix identifies whether
the gap is caused by scheduler orchestration, attention, KV movement, or model
execution.

## Promotion status

The harness is ready for Kaggle/T4 execution. The comparative phase is not
complete until the generated vLLM rows and the environment metadata are
reviewed.

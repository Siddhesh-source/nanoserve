# Critic report: NanoServe versus vLLM benchmark

## Scope

Reviewed `benchmarks/compare_vllm.py`, its unit tests, local NanoServe smoke
run, optional dependency behavior, and comparison documentation.

## Findings

- Backend runs are isolated in subprocesses to prevent CUDA allocator and model
  state contamination.
- vLLM is optional and absent from the Windows development environment; normal
  NanoServe installation remains unchanged.
- The same deterministic prompt text, dtype, output limit, concurrency, warmup,
  and repetition parameters are passed to both backends.
- The vLLM offline API does not provide token arrival timestamps, so TTFT and
  inter-token metrics remain null rather than being fabricated.
- NanoServe local smoke cases completed with cleanup checks passing.
- Invalid backend names are rejected before spawning a process.

## Open concern

The actual vLLM head-to-head matrix is not yet measured because vLLM requires a
Linux CUDA environment unavailable on the local Windows machine. The benchmark
page labels this explicitly and provides the Kaggle command.

## Verdict

**PASS WITH CONCERN.** The harness is ready and locally validated, but the
phase's comparative result is pending a Linux CUDA execution.

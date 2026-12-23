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

## Findings from the completed matrix

The Kaggle T4 matrix completed with three repetitions after one warmup at
concurrency 1, 4, 16, and 32. NanoServe reached 69.2%, 34.6%, 26.8%, and
22.4% of vLLM throughput respectively. NanoServe cleanup passed in every row.
The vLLM memory counter reported 0 MB because its allocator was not visible to
Torch's counter, so that field is explicitly rejected as invalid evidence.

## Verdict

**PASS WITH CONCERN.** The comparative phase is complete with reproducible T4
throughput evidence. The next optimization target is NanoServe's high-
concurrency batching/decode path; vLLM memory remains unmeasured.

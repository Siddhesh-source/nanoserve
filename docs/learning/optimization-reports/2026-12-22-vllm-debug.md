# Optimization Gate: vLLM Comparison Failure Diagnostics

## Target

Turn an opaque remote benchmark failure into a reproducible, actionable failure
record before spending another GPU allocation.

## Root cause and alternatives

The parent subprocess wrapper dropped the child traceback and most environment
facts. Retrying the same kernel would not improve the evidence. A larger log
stream alone could flood Kaggle output, so the selected design emits a compact
startup record and preserves a bounded full failure tail.

## Implemented improvement

`benchmarks/compare_vllm.py` now:

1. emits `NANOSERVE_BENCHMARK_RUNTIME` with non-secret runtime and workload facts;
2. sets `PYTHONUNBUFFERED=1` for child log delivery;
3. includes the exact command, exit status, stdout, stderr, and traceback on
   failure; and
4. bounds diagnostic output to 12,000 characters.

## Evidence

The real local CLI path was run with the vLLM backend absent. It reported the
runtime record and full `ModuleNotFoundError` traceback, proving the parent no
longer masks the child root cause. The focused tests and full suite passed.

## Promotion decision

Promote the diagnostics and submit one new Kaggle version only after the local
verification gate. The remote benchmark remains pending because no valid
NanoServe-versus-vLLM measurement exists yet.

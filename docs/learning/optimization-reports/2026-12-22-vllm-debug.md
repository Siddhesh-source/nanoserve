# Optimization Gate: vLLM Comparison Failure Diagnostics

## Target

Turn an opaque remote benchmark failure into a reproducible, actionable failure
record before spending another GPU allocation.

## Root cause and alternatives

The parent subprocess wrapper dropped the child traceback and most environment
facts. Retrying the same kernel would not improve the evidence. A larger log
stream alone could flood Kaggle output, so the selected design emits a compact
startup record and preserves a bounded full failure tail.

The first instrumented Kaggle run found a second root cause: the base image
resolved Transformers 5.20.2, but NanoServe's adapter is tested against 4.41.2
and supplies legacy tuple `past_key_values`. Transformers 5.20.2's Llama path
requires a Cache object and called `get_query_offset` on that tuple. Installing
the supported Transformers version in the runner is the smallest safe fix;
rewriting the adapter for two cache APIs would expand the phase before the
benchmark has valid baseline evidence.

That install was not viable on Kaggle's Python 3.13.16 image because the
required old `tokenizers` package had no compatible wheel and pip attempted a
source build. The selected improvement is now a small backend adapter that
converts legacy tuples to `DynamicCache` when available and leaves modern cache
instances untouched. This keeps the project compatibility window intact while
allowing a newer Kaggle base image.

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

## Next experiment

Run the NanoServe-only Kaggle smoke against the base Transformers install, keep
vLLM uninstalled during that smoke, and require exit code zero before submitting
the full comparison matrix.

# Critic Gate: vLLM Comparison Failure Diagnostics

## Symptom

The Kaggle comparison kernel ended with `ERROR`, but the benchmark surfaced only
`backend failed: process exited with status 1`. The child traceback was captured
and then discarded by the parent.

## Root cause

`benchmarks/compare_vllm.py` filtered captured child output to a small set of
exception prefixes. Traceback frames, runtime versions, and the exact command
were unavailable, so dependency and environment failures could not be separated
from benchmark logic failures.

The first instrumented Kaggle run supplied the missing evidence: Kaggle's base
image had Transformers 5.20.2, while NanoServe's supported window is 4.41.2.
The Llama forward path called `get_query_offset` on NanoServe's legacy tuple
cache and failed before decode. This is dependency drift, not a GPU allocation
or weight-loading failure.

The attempted downgrade then failed because Kaggle uses Python 3.13.16 and the
old Transformers dependency chain attempted to build `tokenizers` from source.
The application fix is a compatibility adapter that converts legacy tuples to
`DynamicCache` when the installed Transformers version supports it, while
retaining the 4.41.2 legacy path.

## Review result

- The parent now preserves bounded stdout and stderr, the command, and exit code.
- Each child emits a non-secret runtime diagnostic record before backend setup.
- A regression test proves the complete traceback survives parent formatting.
- A second test proves excessive child output is bounded without losing context.
- The real CLI reproduction exposes the local missing-vLLM traceback correctly.
- The Kaggle traceback identifies the Transformers cache API mismatch.
- Local tests cover legacy-to-modern conversion and modern-cache pass-through.

## Verification

- Focused harness tests: 5 passed.
- Full suite: 225 passed, 8 skipped, 14 warnings.
- Coverage: 90.15%, enforced minimum 90%.
- Black, flake8, and `git diff --check`: passed.

## Decision

**PASS WITH FOLLOW-UP.** The diagnostic instrumentation worked and the cache
compatibility fix passes locally. The Kaggle smoke must pass before the
same-model comparison matrix is submitted.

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

## Review result

- The parent now preserves bounded stdout and stderr, the command, and exit code.
- Each child emits a non-secret runtime diagnostic record before backend setup.
- A regression test proves the complete traceback survives parent formatting.
- A second test proves excessive child output is bounded without losing context.
- The real CLI reproduction exposes the local missing-vLLM traceback correctly.
- The Kaggle traceback identifies the Transformers cache API mismatch.

## Verification

- Focused harness tests: 5 passed.
- Full suite: 225 passed, 8 skipped, 14 warnings.
- Coverage: 90.15%, enforced minimum 90%.
- Black, flake8, and `git diff --check`: passed.

## Decision

**PASS WITH FOLLOW-UP.** The diagnostic instrumentation worked. The Kaggle
runner must pin Transformers 4.41.2, then the NanoServe smoke must pass before
the same-model comparison matrix is submitted.

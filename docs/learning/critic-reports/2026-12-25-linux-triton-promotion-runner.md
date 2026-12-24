# Critic report: Linux/Triton promotion runner

## Scope

Reviewed the dedicated `scripts/kaggle_direct_triton.py` runner and the
`benchmarks.retained_kv_capacity --decode-path` extension. The runner clones
the pushed master revision, installs `nanoserve[triton]`, runs the environment
probe and paged-attention tests, then executes generic and direct-Triton
capacity matrices.

## Findings

- The runner is fail-closed: parity and environment checks execute before the
  expensive matrix.
- It uses the repository's declared optional dependency rather than an
  unpinned ad-hoc Triton install.
- Generic and direct-Triton outputs are written separately, preserving an
  apples-to-apples control.
- The benchmark records model, device, decode path, concurrency, throughput,
  TTFT, inter-token latency, memory, and cleanup status.
- The runner does not pin a GPU type, preserving the available accelerator
  allocation policy.

## Verification

- Full suite: 259 passed, 7 skipped.
- Coverage: 90.62%.
- Black, flake8, diff check, and learning-gate verifier: passed.
- Local environment probe: correctly blocked because Triton is absent.

## Decision

**PASS WITH OPEN FOLLOW-UP.** The remote lane is ready for one promotion run,
but its performance result is not yet known. The run must use the pushed
revision and retain both parity and cleanup evidence.

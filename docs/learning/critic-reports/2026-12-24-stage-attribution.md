# Critic report: synchronized serving-stage attribution

## Scope

This change adds opt-in timing around the NanoServe backend stages needed to
explain the remaining vLLM throughput gap:

- prefill;
- cache reconstruction;
- decode forward;
- sampling;
- cache write.

The instrumentation is in `nanoserve/engine/backend.py` and is exposed through
`--profile-stages` in `benchmarks/compare_vllm.py`. The Kaggle runner enables
the flag for the Phase 20 matrix.

## Findings

The implementation is measurement-only and does not change the default
execution path. CUDA synchronization is performed only when profiling is
enabled and only when the backend's actual device is CUDA. This avoids both
normal-path overhead and CPU-device failures.

The local CPU test suite caught an initial incorrect guard: checking global
CUDA availability was insufficient when the model itself was on CPU. The guard
now checks `torch.device(self.model.device).type` before synchronizing.

No end-to-end performance conclusion is made from local CPU tests. The
remaining metric requires the Phase 20 Kaggle run because the local Torch build
is CPU-only.

## Local evidence

- Black check on changed Python files: pass.
- flake8 on changed Python files: pass.
- Focused engine tests: 42 passed.
- Full suite: 254 passed, 7 skipped.
- Coverage: 90.59%, meeting the 90% project gate.

## Open risk

The profiler synchronizes each named stage, so profiled timings are diagnostic
and must not be compared with unprofiled throughput as an apples-to-apples
performance result. The next GPU report must publish the profiling flag,
runtime versions, stage totals, and aggregate throughput together.

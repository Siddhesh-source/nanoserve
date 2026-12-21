# Critic Gate: Int8 batch-scaling benchmark

## Scope and baseline

- Feature: Issue #57, real-model batch scaling for four quantization variants.
- Baseline: merged optional bitsandbytes backend from `c691545`.
- Changed behavior: benchmark and documentation only; no default inference
  backend changed.

## Reviewed paths

The review checked identical model loading, fixed sequence construction,
variant order, backend switching, synchronized warmup/timing, storage and
memory accounting, aggregate versus per-sequence throughput, calibration
measurement, and the explicit prefill-proxy limitation. No scheduler or cache
state is exercised.

## Findings

### High — benchmark is not scheduler throughput

The matrix measures full forward passes at batch sizes 1, 4, and 16. It does
not measure request arrivals, KV-cache allocation, streaming TTFT, inter-token
latency, or cancellation. The report labels this limitation and does not turn
the result into an end-to-end serving claim.

### Medium — bitsandbytes wins only at batch 16

It loses to fp16 at batch 1 and 4, so no default backend change is justified.
The result is promoted only as an opt-in high-concurrency prefill candidate.

### Low — quality metric is a narrow proxy

The fixed calibration perplexity is reported for comparison but is not treated
as broad model-quality evidence.

## Tests and checks

- Batch benchmark: completed on RTX 3050 at all requested batch sizes.
- Existing full suite remains green from the backend PR.
- Black and flake8 passed for the new benchmark.
- Learning-gate verifier passed.

## Decision

**PASS WITH OPEN FOLLOW-UP.** The benchmark is reproducible and correctly
scoped. The next gate is scheduler-integrated throughput and SLO behavior.

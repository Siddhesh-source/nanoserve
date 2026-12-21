# Optimization gate: quantized serving stress

## Drawback observed

The first full-matrix attempt did not drain at concurrency 16. The benchmark
could have waited indefinitely because its arrival map skipped request IDs.
Separately, selecting only bitsandbytes could silently measure floating-point
layers because backend selection assumed a previous variant had quantized the
model.

## Root cause

The arrival map used `step * 4` for both the scheduler step and the request
wave index. Since waves were scheduled at steps 0, 2, 4, and 6, it submitted
0–3, 8–11, and never 4–7 or 12–15. The backend loop reused one mutable model,
so a filtered command could bypass the quantization transformation.

## Improvement implemented

- Compute request IDs from `step // 2` so each scheduled wave has four
  contiguous IDs.
- Load a fresh model per backend variant.
- Quantize every int8 variant before selecting portable, native GEMM, or
  bitsandbytes execution.
- Add case-level progress output.
- Add a bounded drain guard with variant, concurrency, scheduler state, and
  submitted-ID diagnostics.

## Evidence

The corrected full matrix completed all eight cases. Every case had the
expected completed/cancelled split (3/1 at concurrency 4; 12/4 at concurrency
16), and every row reported `cleanup_ok=1`, zero allocated blocks, and zero
logical KV tokens.

## Promotion decision

Native int8 GEMM is promoted to the next optimization investigation, not to a
default serving backend: it reached 9.48 tok/s at concurrency 4 but fell below
fp16 at concurrency 16. Bitsandbytes is explicitly not promoted for serving
latency or throughput from this evidence. The next gate must add repeated runs,
longer outputs, realistic arrivals, and profiler attribution.

# Optimization gate: quantized serving

## Drawbacks investigated

The previous stress result showed that native int8 improved memory and some
prefill cases but lost latency at higher concurrency. The remaining questions
were whether scheduler control, direct paged decode, or repeated dequantization
was the dominant problem.

## Experiments and root causes

1. Stage attribution showed scheduler control was only about 7 ms, while model
   prefill and decode consumed seconds. Scheduler micro-optimizations were not
   the highest-value target.
2. Direct paged Llama decode was much slower than the generic backend because
   Python-side layer orchestration and attention staging outweighed avoiding
   compact past reconstruction.
3. A dense dequantized-weight cache did not improve end-to-end serving and
   more than doubled memory, so repeated dequantization is not safely solved by
   retaining every dense weight on a 4 GB GPU.
4. A batched past reconstruction refactor had no stable positive signal and was
   removed rather than promoted.

## Implemented improvement

The stress benchmark now supports opt-in synchronized stage attribution through
`--profile-stages`, records prefill/decode/scheduler-control timings, and
supports explicit direct-path comparison. This makes future optimization work
target the measured model stage instead of guessing from total latency.

## Promotion decision

No serving backend or default decode path is changed. The next optimization
must address small-batch quantized decode with fused activation quantization and
projection, or a backend that provides that capability. The current evidence
does not justify promoting native int8 or bitsandbytes for default serving.

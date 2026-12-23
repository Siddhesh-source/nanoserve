# Optimization gate: vectorized decode mask construction

## Target and baseline

The unmet project metric is high-concurrency throughput: the latest retained-
past comparison reached 32.9% of vLLM at concurrency 32 against a 50–70%
project target. Profiling evidence identified repeated Python-side decode
batch setup as one small component. The baseline built an all-zero mask and
filled each row in a Python loop.

## Root-cause analysis

- Classification: throughput and latency control overhead.
- Model execution, KV movement, and scheduler work remain dominant and were
  not conflated with this microbenchmark.
- The row loop performs one Python iteration per active request and repeats
  work that can be expressed as tensor broadcasting.

## Strategies

Selected: build `length_tensor`, broadcast against `arange(max_length + 1)`,
force the current-token column to one, and derive `position_ids` from the same
length tensor.

Rejected after measurement:

1. `torch.nn.utils.rnn.pad_sequence` for retained past tensors: 12.3% slower
   than the old path at batch 32 on the local CPU.
2. Preallocated retained-past buffers with per-row copies: 17.0% slower at
   batch 32 on the same CPU.
3. Keeping the old row loop: preserves the measured high-concurrency control
   overhead and gives no improvement.

## Evidence

The reproducible command is:

```text
python -m benchmarks.decode_mask --output results/decode_mask.json
```

Local CPU medians showed vectorized setup improvements of 49.9% at batch 4,
86.5% at batch 16, and 92.7% at batch 32. Batch 1 was 85.6% slower, so this
change is justified for the high-concurrency path but does not claim a
single-request latency win.

## Promotion decision

Promote the vectorized mask construction in the generic decode path. Do not
promote any retained-past padding rewrite. The vLLM target remains open because
this is not an end-to-end GPU result.

## Remaining blocker and next experiment

Run the identical TinyLlama 1/4/16/32 CUDA comparison with synchronization and
the retained-past option, then measure whether the control reduction survives
model execution. If it does not materially move throughput, profile the next
largest stage rather than stacking speculative micro-optimizations.

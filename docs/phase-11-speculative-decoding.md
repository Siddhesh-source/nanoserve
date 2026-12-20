# Phase 11: Exact Greedy Speculative Decoding

## Decision

NanoServe now has an opt-in speculative decoder. A draft model proposes a fixed
window of greedy tokens, the target evaluates the prompt plus that window in
one forward pass, and NanoServe accepts the longest matching prefix. At the
first mismatch it emits the target token instead of the draft token. The target
model therefore remains the authority for every output token.

This phase intentionally supports greedy decoding only. Temperature, top-k, and
top-p generation need probability-based acceptance/rejection and are a separate
correctness design, not a silent extension of this implementation.

## Implementation

- `nanoserve/speculative.py`: algorithm, validation, and `SpeculativeStats`.
- `nanoserve/model.py`: explicit `Model.generate_speculative` entry point.
- `benchmarks/speculative.py`: compatible real-model comparison.
- `tests/test_speculative.py`: matching-draft, mismatching-draft, EOS, limits,
  and unsupported-sampling coverage.

The decoder records draft proposals, accepted tokens, target and draft forward
counts, fallback tokens, and acceptance rate. It does not mutate the scheduler
or default backend path until a full serving integration phase validates KV
ownership and cancellation behavior.

## Correctness gate

The key invariant is:

```text
speculative(target, draft, prompt) == target-only-greedy(target, prompt)
```

Tests cover both a perfect draft and a deliberately wrong draft. The wrong
draft test is important: a speculative optimization must degrade to target
tokens, never produce draft-model output. EOS and invalid configuration paths
are also tested.

## Real-model benchmark

Command:

```text
python -m benchmarks.speculative \
  --target-model <target-model> \
  --draft-model <compatible-draft-model> \
  --device cuda --dtype float16 --max-new-tokens 32 --draft-tokens 4
```

The target and draft tokenizers must have identical vocabularies. The benchmark
reports target-only latency, speculative latency, speedup, acceptance rate,
target/draft forward counts, device, dtype, and token counts. It synchronizes
CUDA before and after each timed region.

## Recorded local smoke

Command:

```text
python -m benchmarks.speculative --target-model hf-internal-testing/tiny-random-GPTNeoXForCausalLM --draft-model hf-internal-testing/tiny-random-GPTNeoXForCausalLM --device cpu --dtype float32 --max-new-tokens 8 --draft-tokens 2
```

Result: target-only 1,955.94 ms, speculative 53.09 ms, acceptance 100%,
three target forwards, six draft forwards, and exact output parity.

This is a benchmark-contract smoke only. The target and draft are the same
model, the device is CPU, and the baseline intentionally uses the educational
full-prefix `Model.generate` path. It must not be reported as the desired
real-GPU speedup or as evidence that a smaller draft model is beneficial.

## Interpretation and current limitation

The algorithm is correct and locally testable, but this environment currently
has a CPU-only PyTorch build even though the RTX 3050 driver is visible through
`nvidia-smi`. Therefore no GPU speedup number is recorded here. A real speedup
also depends on using a materially smaller compatible draft model and a high
acceptance rate; using the same model as both target and draft is a correctness
smoke, not a performance claim.

The next integration gate is scheduler-level speculative execution with KV
cache ownership, cancellation, EOS, and mixed-request cleanup. Until that is
implemented, this phase remains an explicit model-level API and the normal
generation path remains unchanged.

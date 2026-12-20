# Phase 11: Exact Greedy Speculative Decoding

## Decision

NanoServe now has an opt-in speculative decoder. A draft model proposes a fixed
window of greedy tokens, the target evaluates the prompt plus that window in
one forward pass, and NanoServe accepts the longest matching prefix. At the
first mismatch it emits the target token instead of the draft token. The target
model therefore remains the authority for every output token.

Greedy decoding uses exact token matching. Temperature, top-k, and top-p use
the exact probability-ratio acceptance/rejection rule from the speculative
decoding paper: accepted draft tokens retain the target distribution, while a
rejected token is sampled from the normalized positive residual `max(p-q, 0)`.

## Implementation

- `nanoserve/speculative.py`: algorithm, validation, and `SpeculativeStats`.
- `nanoserve/model.py`: explicit `Model.generate_speculative` entry point.
- `benchmarks/speculative.py`: compatible real-model comparison.
- `tests/test_speculative.py`: matching-draft, mismatching-draft, EOS, limits,
  probability acceptance, and Hugging Face cache coverage.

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
are also tested. A statistical test samples 2,000 one-token runs with different
target and draft distributions and checks that the repaired output tracks the
target distribution within tolerance.

## Real-model benchmark

Command:

```text
python -m benchmarks.speculative \
  --target-model <target-model> \
  --draft-model <compatible-draft-model> \
  --device cuda --dtype float16 --max-new-tokens 32 --draft-tokens 4
```

The target and draft tokenizers must have identical vocabularies. The benchmark
reports target-only, uncached speculative, and KV-cached speculative latency,
speedup, acceptance rate, target/draft forward counts, device, dtype, and token
counts. It synchronizes CUDA before and after each timed region and uses one
warmup plus three timed repetitions by default.

## Recorded local smoke

Command:

```text
python -m benchmarks.speculative --target-model hf-internal-testing/tiny-random-GPTNeoXForCausalLM --draft-model hf-internal-testing/tiny-random-GPTNeoXForCausalLM --device cpu --dtype float32 --max-new-tokens 8 --draft-tokens 2
```

Result from one warmup and three timed repetitions: target-only median
46.39 ms, uncached speculative median 51.27 ms, and KV-cached speculative
median 66.18 ms; acceptance 100%, five target forwards, nine draft forwards,
and exact output parity.

This is a benchmark-contract smoke only. The target and draft are the same
model, the device is CPU, and the baseline intentionally uses the educational
full-prefix `Model.generate` path. On this tiny same-model CPU workload, cache
bookkeeping is slower than the baseline, so the result is a no-go for this
configuration, not a deployment speedup claim. A smaller compatible draft and
GPU measurement are required to evaluate the intended use case.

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

Research basis: [Leviathan et al., 2023](https://arxiv.org/abs/2211.17192),
[Block Verification Accelerates Speculative Decoding](https://arxiv.org/abs/2403.10444),
and the [vLLM speculative-decoding documentation](https://docs.vllm.ai/en/stable/features/speculative_decoding/).

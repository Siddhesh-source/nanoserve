# Critic report: direct block-aware model path

## Scope

Reviewed the Phase 24 backend change: direct GPT-NeoX/Llama decode now uses
batched paged-cache writes, and Llama exposes the opt-in `use_direct_triton`
kernel selection. Generic Hugging Face decoding is unchanged by default.

## Lifecycle review

- Direct decode still reads the authoritative paged cache and writes only the
  current token for each active request.
- `write_batch` preserves sequence ownership and copy-on-write validation.
- Current K/V shapes are converted to the cache's `(batch, tokens, heads,
  head_dim)` contract before the indexed write.
- The Triton flag is opt-in and fails explicitly when Triton is unavailable;
  it does not silently change numerical behavior.
- Existing direct-path tests cover token generation and cache persistence.

## Findings

### Medium: direct SDPA is slower in the local real-model smoke

TinyLlama on the RTX 3050 measured generic cold/warm TTFT of 226.47/193.05 ms
versus direct SDPA 258.71/311.14 ms. This is a performance no-go, not a
correctness defect.

### Medium: Triton cannot be validated locally

The Windows environment has CUDA PyTorch but no Triton package. The explicit
error is reproducible and documented. Linux/Triton validation is required
before making a fused direct path a promotion candidate.

## Verification

- Direct backend test: passed.
- Paged attention tests: 8 passed, 2 skipped.
- Black and flake8: passed.
- Real direct SDPA smoke: completed without cleanup failure.

## Decision

**PASS WITH OPEN FOLLOW-UP.** The change is safe and opt-in, but direct SDPA is
not promoted and Triton remains an external environment blocker.

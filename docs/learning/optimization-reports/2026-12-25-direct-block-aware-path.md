# Optimization gate: direct block-aware model path

## Target and baseline

The target was to remove generic Hugging Face padded-cache overhead from decode
without changing exact tokens. The local real-model smoke used TinyLlama 1.1B,
fp16, NVIDIA RTX 3050 Laptop GPU, 32 prompt tokens, one generated token, one
repetition, and the same prefix-cache scheduler workload.

## Research basis

PagedAttention ([Kwon et al.](https://arxiv.org/abs/2309.06180)) supports direct
logical block addressing. FlashInfer ([Ye et al.](https://arxiv.org/abs/2501.01005))
supports composable block-sparse storage and load-balanced serving kernels.
NanoServe's existing Triton online-softmax kernel is the appropriate local
implementation direction; this phase integrates its selection into the model
path without making it the default.

## Implementation

- Added `use_direct_triton` to `HuggingFaceBackend`.
- Direct GPT-NeoX and Llama attention can select Triton or SDPA.
- Replaced direct-path per-request page writes with `write_batch`.
- Kept generic decoding and default direct SDPA behavior unchanged.

## Results

| Path | Cold TTFT | Warm TTFT | Decision |
|---|---:|---:|---|
| Generic HF | 226.47 ms | 193.05 ms | baseline |
| Direct Llama + SDPA | 258.71 ms | 311.14 ms | no-go |
| Direct Llama + Triton | unavailable | unavailable | Triton not installed |

The direct SDPA path is slower in this workload. The Triton path was not
executed because the local Windows environment does not have Triton installed;
fabricating a result or launching Kaggle to compensate would violate the
project's remote-GPU gate.

## Rejected alternatives

- Making direct SDPA the default: rejected by the measured regression.
- Silently falling back from Triton: rejected because it would hide an
  unverified performance mode.
- Running another Kaggle exploration: rejected because the local candidate is
  not yet supported by a complete dependency and correctness preflight.

## Decision

**No-go for performance promotion.** Batched direct writes are retained as a
safe implementation improvement, but the next serious candidate is a fused
direct path validated in a Linux/Triton environment or a custom CUDA backend.
No Kaggle run is warranted for this candidate.

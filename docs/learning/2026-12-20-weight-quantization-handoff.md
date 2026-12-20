# Learning Handoff: Weight-only int8 quantization

## Implemented

`nanoserve/quantization.py` stores one int8 weight per quantized value and one
float32 scale per output channel. `quantize_model` recursively transforms
eligible linear layers, preserves `lm_head` and `embed_out` by default, and
returns storage accounting. The benchmark and tests are in
`benchmarks/quantization.py` and `tests/test_quantization.py`.

## Engineering ownership points

- The representation saves memory, but the reference forward dequantizes on
  every call.
- A small calibration perplexity change does not prove downstream quality.
- Output-head exclusion protects the final logits from an unnecessary
  quantization error source.
- A fused int8 GEMM backend is required before claiming latency improvement.

## Open conceptual gap

The next phase should compare calibration-aware methods such as AWQ/GPTQ or a
production backend against this portable reference, with the same exact
correctness and storage accounting. It should also measure scheduler-integrated
streaming rather than only full-forward latency.

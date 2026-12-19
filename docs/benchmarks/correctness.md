# Correctness: Hugging Face Reference Comparison

## Question

Does NanoServe produce the same greedy tokens as the Hugging Face reference?

## Workload and method

- Model: `hf-internal-testing/tiny-random-GPTNeoXForCausalLM`
- Runtime: CPU test path, PyTorch and Transformers
- Prompts: the test suite requires at least 50 diverse prompts
- Checks: single-token generation, multi-token generation, logits, and batch generation
- Command: `python -m pytest tests/test_correctness.py -q`

The NanoServe model and Hugging Face reference are loaded separately. Generated
token IDs are compared directly, not only decoded text, so tokenization changes
cannot hide a mismatch.

## Recorded result

The full local suite passed with `129 passed, 4 skipped`. The correctness suite
is part of that run and its assertions passed. This supports the current
correctness baseline for the tiny reference model and prompt set.

## Interpretation and limits

The result means the current greedy decoder agrees with the reference for the
covered prompts and generation lengths. It does not prove correctness for
TinyLlama, sampling distributions, quantized weights, or every model
architecture. TinyLlama token-for-token validation remains a required follow-up
after its weights are available locally.

# Phase 1: Model Loading and Decoding

## Project state

- Implemented: Hugging Face configuration, tokenizer, and causal-LM loading; forward pass; encoding and decoding; greedy, temperature, top-k, and top-p sampling; correctness tests.
- Proposed or next: Validate full TinyLlama 1.1B FP16 weights locally, then implement the paged KV cache phase.
- Source files: `nanoserve/model.py`, `nanoserve/sampling.py`.
- Tests and evidence: `tests/test_model.py`, `tests/test_sampling.py`, and `tests/test_correctness.py` compare NanoServe behavior with Hugging Face.

## Roadmap

| Order | Concept | Priority | Why it matters | Project location | Prerequisites |
|---|---|---|---|---|---|
| 1 | Text, tokens, and token IDs | P1 | Explains the text-to-tensor boundary | `Model.encode()` | Basic strings and arrays |
| 2 | Model loading and dtype/device | P1 | Explains weights, placement, and memory | `ModelLoader.load()` | Tokens and tensors |
| 3 | Logits and greedy decoding | P1 | Explains next-token selection | `Model.forward()`, `greedy_sample()` | Tensor shapes |
| 4 | Autoregressive generation | P1 | Explains repeated decode steps | `Model.generate()` | Logits and greedy decoding |
| 5 | Sampling controls | P1 | Explains controlled randomness | `nanoserve/sampling.py` | Probability distributions |
| 6 | Reference correctness testing | P2 | Explains token-perfect verification | `tests/test_correctness.py` | Concepts 1–5 |
| 7 | KV cache and paged memory | P1 | Prepares for the next performance phase | Planned cache component | Autoregressive generation |

## Concept notes

### Text, tokens, and token IDs

Status: Currently learning. The lesson covered why the model receives numeric vocabulary IDs, how `Model.encode()` produces a `(batch, sequence)` tensor, why the reference and NanoServe tokenizers must match, and how padding requires an attention mask. Assessment questions are pending.

Key project path:

```text
text → Model.encode() → input_ids → Model.forward() → logits
     → sampler → generated token IDs → Model.decode() → text
```

## Open gaps

- Answer the three tokenization assessment questions before marking this concept understood.

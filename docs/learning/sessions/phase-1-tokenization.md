# Phase 1 Learning: Text, Tokens, and Token IDs

## Project state

Model loading and decoding are implemented in `nanoserve/model.py` and `nanoserve/sampling.py`. Hugging Face correctness tests are in `tests/test_correctness.py`. Paged KV cache, batching, and API components are future work.

## Phase roadmap

| Order | Concept | Priority | Why it matters | Project location | Prerequisites |
|---|---|---|---|---|---|
| 1 | Text, tokens, and token IDs | P1 | Explains the text-to-tensor boundary | `Model.encode()` | Basic strings and arrays |
| 2 | Model loading and dtype/device | P1 | Explains weights, placement, and memory | `ModelLoader.load()` | Tokens and tensors |
| 3 | Logits and greedy decoding | P1 | Explains next-token selection | `Model.forward()`, `greedy_sample()` | Tensor shapes |
| 4 | Autoregressive generation | P1 | Explains repeated decode steps | `Model.generate()` | Logits and greedy decoding |
| 5 | Sampling controls | P1 | Explains controlled randomness | `nanoserve/sampling.py` | Probability distributions |
| 6 | Reference correctness testing | P2 | Explains token-perfect verification | `tests/test_correctness.py` | Concepts 1–5 |
| 7 | KV cache and paged memory | P1 | Prepares for the next performance phase | Planned cache component | Autoregressive generation |

## Concept 1: Text, tokens, and token IDs

### Intuition

NanoServe cannot send the string `"Hello world"` directly into a neural network. The model works with numbers.

A tokenizer converts text into small pieces called tokens, then maps each token to an integer ID:

```text
"Hello world"
      ↓ tokenizer
["Hello", " world"]
      ↓ vocabulary lookup
[15496, 995]
```

The exact pieces are model-specific. A token may be a whole word, part of a word, punctuation, whitespace, or a non-English character sequence.

The tokenizer is like a system that converts sentences into numbered tiles. The model operates on tile numbers, not the original sentence. The analogy stops being exact because tokenization is algorithmic and model-specific, not a normal dictionary lookup.

### Problem and motivation

Transformers operate on numeric tensors rather than strings. Token IDs provide a finite vocabulary, compact integer inputs, and a stable interface for embedding lookup.

### Technical definition

A tokenizer maps text to a sequence of vocabulary indices. Each index selects one row from the model’s embedding table, producing a vector representation used by the transformer.

### Internal working

```text
string
  ↓ tokenizer.encode(...)
token IDs: shape (batch_size, sequence_length)
  ↓ embedding lookup
vectors: shape (batch_size, sequence_length, hidden_size)
  ↓ transformer layers
logits
```

In `Model.encode()`:

```python
encoded = self.tokenizer.encode(text, return_tensors="pt")
return encoded.to(self.device)
```

`return_tensors="pt"` requests a PyTorch tensor. `.to(self.device)` moves that tensor to the same device as the model.

### Project application

The current path is:

```text
user text
  → Model.encode()
  → input_ids
  → Model.forward()
  → logits
  → greedy_sample() or another Sampler
  → generated token ID
  → Model.decode()
  → output text
```

`Model.decode()` reverses the final step by converting token IDs back into text.

The correctness tests use the same tokenizer for NanoServe and the Hugging Face reference model. If the tokenizers differ, the models may receive different inputs even when the prompt strings look identical.

### Alternatives and trade-offs

Character-level tokenization uses more input positions because every character becomes a separate ID, increasing attention cost.

Word-level tokenization creates shorter sequences but needs a huge vocabulary and struggles with unknown or newly formed words.

Subword tokenization is a practical compromise: common words are efficient, while unfamiliar words can be represented as smaller pieces.

### Production engineering

Common failure modes:

- Using a tokenizer from a different model.
- Forgetting special tokens expected by the model.
- Sending CPU `input_ids` to a CUDA model.
- Padding a batch without passing the matching `attention_mask`.
- Assuming one word always equals one token.
- Decoding with the wrong tokenizer.

A useful debugging check is:

```python
print(input_ids.shape)
print(input_ids[0].tolist())
print(model.decode(input_ids[0]))
```

Compare the tokenizer, IDs, shape, and decoded text against the Hugging Face reference.

### Interview preparation

#### 20–30 second answer

> A tokenizer converts user text into vocabulary IDs because the transformer operates on numeric tensors rather than strings. NanoServe uses the Hugging Face tokenizer in `Model.encode()`, moves the resulting `(batch, sequence)` tensor to the model device, and later converts generated IDs back to text with `Model.decode()`. Using the same tokenizer as the reference model is required for token-level correctness.

#### 60–90 second answer

> Tokenization is the boundary between the text interface and the numerical model interface. The tokenizer splits text into model-specific subword tokens and maps them to vocabulary IDs. Those IDs index the embedding table, producing vectors shaped `(batch, sequence, hidden_size)`. In NanoServe, `Model.encode()` creates a PyTorch tensor and moves it to the configured device, while `decode()` reverses the process. The key correctness invariant is that NanoServe and the Hugging Face reference use the same tokenizer and special-token behavior, otherwise identical prompt strings can produce different input IDs and invalidate the comparison.

#### Common misconceptions

- The model does not read words directly. It reads token IDs and their embeddings.
- A token is not always a word. It can include spaces, punctuation, or a word fragment.
- Tokenization is not independent of the model. Model families can use different vocabularies.
- Matching decoded text alone does not prove matching computation. Tests should compare token IDs and logits.

### Understanding check

1. If two models receive the same string but use different tokenizers, why can their outputs differ before any model weights are examined?
2. `input_ids` has shape `(2, 10)`. What do `2` and `10` represent?
3. A batched prompt is padded to length 10, but the attention mask is omitted. What kind of correctness problem could this create?

## Status

Currently learning. The assessment questions above are pending. Do not mark this concept understood until the answers demonstrate the mechanism.

"""End-to-end direct decode tests across variable-length requests."""

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from nanoserve.cache import KVCacheConfig, PagedKVCache
from nanoserve.engine import HuggingFaceBackend, ModelBatchItem
from nanoserve.model import Model
from nanoserve.sampling import greedy_sample

MODEL_NAME = "hf-internal-testing/tiny-random-GPTNeoXForCausalLM"


@pytest.fixture(scope="module")
def direct_model() -> tuple[Model, torch.nn.Module, AutoTokenizer]:
    """Load one small GPT-NeoX model for integrated direct-decode checks."""

    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float32).eval()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    return Model(model, tokenizer, model.config, "cpu"), model, tokenizer


def test_variable_length_batch_matches_full_prefix_reference(direct_model) -> None:
    """Several decode steps must match Hugging Face for different block counts."""

    wrapped, reference, tokenizer = direct_model
    prompts = ["A", "The quick brown fox jumps over the lazy dog"]
    prompt_ids = [tokenizer.encode(prompt, return_tensors="pt") for prompt in prompts]
    cache = PagedKVCache(
        KVCacheConfig(
            256,
            2,
            reference.config.num_hidden_layers,
            reference.config.num_attention_heads,
            reference.config.hidden_size // reference.config.num_attention_heads,
            dtype=torch.float32,
        )
    )
    backend = HuggingFaceBackend(wrapped, cache)
    request_ids = ("short", "long")
    for request_id, ids in zip(request_ids, prompt_ids):
        cache.allocate_sequence(request_id, reserved_tokens=ids.shape[1] + 3)
        cache.append_tokens(request_id, ids.shape[1])
        backend.prefill(
            (
                ModelBatchItem(
                    request_id, tuple(ids[0].tolist()), cache.get_block_table(request_id), 0
                ),
            )
        )

    expected = [ids.clone() for ids in prompt_ids]
    actual = {request_id: [] for request_id in request_ids}
    for step in range(3):
        batch = []
        for request_id, ids in zip(request_ids, prompt_ids):
            cache.append_tokens(request_id, 1)
            batch.append(
                ModelBatchItem(
                    request_id,
                    (int(expected[request_ids.index(request_id)][0, -1]),),
                    cache.get_block_table(request_id),
                    ids.shape[1] + step,
                )
            )
        tokens = backend.decode(tuple(batch))
        for index, request_id in enumerate(request_ids):
            reference_token = greedy_sample(reference(expected[index]).logits[:, -1, :]).item()
            assert tokens[request_id] == reference_token, (
                f"model={MODEL_NAME} request={request_id} step={step} "
                f"prompt_length={ids.shape[1]} direct={tokens[request_id]} "
                f"reference={reference_token}"
            )
            expected[index] = torch.cat(
                (expected[index], torch.tensor([[reference_token]], dtype=torch.long)), dim=1
            )
            actual[request_id].append(tokens[request_id])

    assert all(len(tokens) == 3 for tokens in actual.values())

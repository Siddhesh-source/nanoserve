"""Correctness and failure-path tests for greedy speculative decoding."""

import pytest
import torch

from nanoserve.model import load_model
from nanoserve.sampling import Sampler
from nanoserve.speculative import speculative_generate


class IncrementModel:
    """Small deterministic model whose next token is a function of the last token."""

    def __init__(self, step: int, vocabulary: int = 32) -> None:
        self.step = step
        self.vocabulary = vocabulary

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        logits = torch.full((*input_ids.shape, self.vocabulary), -100.0, dtype=torch.float32)
        next_tokens = (input_ids + self.step) % self.vocabulary
        logits.scatter_(-1, next_tokens.unsqueeze(-1), 0.0)
        return logits


class ConstantModel:
    """Toy model with a fixed categorical next-token distribution."""

    def __init__(self, logits: list[float]) -> None:
        self.logits = torch.tensor(logits, dtype=torch.float32)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.logits.expand(input_ids.shape[0], input_ids.shape[1], -1).clone()


def test_matching_draft_preserves_target_tokens_and_reduces_target_forwards() -> None:
    """A matching draft should accept every proposal and retain exact output."""

    target = IncrementModel(step=1)
    draft = IncrementModel(step=1)
    prompt = torch.tensor([[3, 4]], dtype=torch.long)

    actual, stats = speculative_generate(target, draft, prompt, max_new_tokens=7, draft_tokens=3)

    expected = prompt.clone()
    for _ in range(7):
        expected = torch.cat((expected, ((expected[:, -1] + 1) % 32)[:, None]), dim=1)
    assert torch.equal(actual, expected)
    assert stats.accepted_tokens == stats.draft_tokens
    assert stats.target_forwards < 7
    assert stats.acceptance_rate == 1.0


def test_mismatching_draft_falls_back_to_target_exactly() -> None:
    """A bad proposal must never change target-only greedy output."""

    target = IncrementModel(step=1)
    draft = IncrementModel(step=2)
    prompt = torch.tensor([[3, 4]], dtype=torch.long)

    actual, stats = speculative_generate(target, draft, prompt, max_new_tokens=5, draft_tokens=3)

    expected = prompt.clone()
    for _ in range(5):
        expected = torch.cat((expected, ((expected[:, -1] + 1) % 32)[:, None]), dim=1)
    assert torch.equal(actual, expected)
    assert stats.accepted_tokens == 0
    assert stats.fallback_tokens == 5
    assert stats.acceptance_rate == 0.0


def test_eos_stops_after_verified_token() -> None:
    """EOS is honored whether the verified token came from acceptance or fallback."""

    target = IncrementModel(step=1)
    prompt = torch.tensor([[3, 4]], dtype=torch.long)

    actual, _ = speculative_generate(
        target, target, prompt, max_new_tokens=10, draft_tokens=4, eos_token_id=5
    )

    assert actual.tolist() == [[3, 4, 5]]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_new_tokens": -1},
        {"max_new_tokens": 1, "draft_tokens": 0},
    ],
)
def test_invalid_generation_limits_are_rejected(kwargs: dict[str, int]) -> None:
    """Invalid limits must fail before either model executes."""

    prompt = torch.tensor([[1]], dtype=torch.long)
    with pytest.raises(ValueError):
        speculative_generate(IncrementModel(1), IncrementModel(1), prompt, **kwargs)


def test_temperature_sampling_uses_probability_acceptance() -> None:
    """Probability-ratio acceptance supports stochastic generation exactly."""

    prompt = torch.tensor([[1]], dtype=torch.long)
    torch.manual_seed(3)
    actual, stats = speculative_generate(
        IncrementModel(1),
        IncrementModel(1),
        prompt,
        max_new_tokens=4,
        sampler=Sampler(strategy="temperature", temperature=1.0),
    )

    assert actual.shape == (1, 5)
    assert stats.acceptance_rate == 1.0


def test_probability_ratio_sampling_matches_target_distribution() -> None:
    """Rejected draft samples must be repaired into the target distribution."""

    target = ConstantModel([2.0, 1.0, 0.0])
    draft = ConstantModel([0.0, 2.0, 1.0])
    target_probabilities = torch.softmax(target.logits, dim=-1)
    counts = torch.zeros(3, dtype=torch.float32)
    prompt = torch.tensor([[0]], dtype=torch.long)

    torch.manual_seed(11)
    for _ in range(2000):
        output, _ = speculative_generate(
            target,
            draft,
            prompt,
            max_new_tokens=1,
            draft_tokens=1,
            sampler=Sampler(strategy="temperature", temperature=1.0),
        )
        counts[output[0, -1]] += 1

    observed = counts / counts.sum()
    assert torch.allclose(observed, target_probabilities, atol=0.04)


def test_huggingface_kv_cache_path_matches_target_only() -> None:
    """The production wrapper must use cached verification without token drift."""

    model_name = "hf-internal-testing/tiny-random-GPTNeoXForCausalLM"
    target = load_model(model_name, device="cpu", dtype=torch.float32)
    draft = load_model(model_name, device="cpu", dtype=torch.float32)
    prompt = target.encode("Hello world")

    expected = target.generate(prompt, max_new_tokens=5)
    actual, stats = target.generate_speculative(draft, prompt, max_new_tokens=5, draft_tokens=2)

    assert torch.equal(actual, expected)
    assert stats.acceptance_rate == 1.0
    assert stats.target_forwards < 5

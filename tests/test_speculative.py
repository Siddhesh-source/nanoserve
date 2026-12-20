"""Correctness and failure-path tests for greedy speculative decoding."""

import pytest
import torch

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


def test_sampling_modes_are_not_silently_claimed_exact() -> None:
    """Non-greedy sampling requires a separate probability acceptance algorithm."""

    prompt = torch.tensor([[1]], dtype=torch.long)
    with pytest.raises(ValueError, match="greedy"):
        speculative_generate(
            IncrementModel(1),
            IncrementModel(1),
            prompt,
            max_new_tokens=1,
            sampler=Sampler(strategy="temperature", temperature=1.0),
        )

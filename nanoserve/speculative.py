"""Exact greedy speculative decoding.

The draft model proposes a short token window. The target model evaluates the
prompt plus that complete window once, then accepts the longest prefix whose
tokens match the target's greedy choices. A mismatch is replaced by the
target's token at that position, preserving target-only greedy semantics.
"""

from dataclasses import dataclass
from typing import Optional, Protocol, Tuple

import torch

from .sampling import Sampler


class GreedyModel(Protocol):
    """Minimal model interface required by speculative decoding."""

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Return logits with shape ``(batch, sequence, vocabulary)``."""


@dataclass(frozen=True)
class SpeculativeStats:
    """Counters describing one speculative generation run."""

    draft_tokens: int
    accepted_tokens: int
    target_forwards: int
    draft_forwards: int
    fallback_tokens: int

    @property
    def acceptance_rate(self) -> float:
        """Return the fraction of proposed tokens accepted by the target."""

        if self.draft_tokens == 0:
            return 0.0
        return self.accepted_tokens / self.draft_tokens


def speculative_generate(
    target: GreedyModel,
    draft: GreedyModel,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    draft_tokens: int = 4,
    eos_token_id: Optional[int] = None,
    sampler: Optional[Sampler] = None,
) -> Tuple[torch.Tensor, SpeculativeStats]:
    """Generate tokens with exact greedy target verification.

    Args:
        target: The model whose greedy output must be preserved.
        draft: A smaller model used only to propose tokens.
        input_ids: A single prompt with shape ``(1, sequence_length)``.
        max_new_tokens: Maximum number of tokens to append.
        draft_tokens: Maximum proposal window per target verification.
        eos_token_id: Optional token that ends the request.
        sampler: Optional sampler. Only greedy sampling is exact in this phase.

    Returns:
        The prompt plus generated tokens, and counters for the run.

    Raises:
        ValueError: If the input or configuration is unsupported.
    """

    _validate_inputs(input_ids, max_new_tokens, draft_tokens, sampler)
    generated = input_ids.clone()
    draft_count = 0
    accepted_count = 0
    target_forwards = 0
    draft_forwards = 0
    fallback_count = 0

    while generated.shape[1] - input_ids.shape[1] < max_new_tokens:
        remaining = max_new_tokens - (generated.shape[1] - input_ids.shape[1])
        proposal_limit = min(draft_tokens, remaining)
        proposal = generated
        proposed_tokens = []
        for _ in range(proposal_limit):
            draft_logits = draft.forward(proposal)
            draft_forwards += 1
            next_token = torch.argmax(draft_logits[:, -1, :], dim=-1)
            proposed_tokens.append(next_token)
            proposal = torch.cat((proposal, next_token[:, None]), dim=1)
            if eos_token_id is not None and int(next_token.item()) == eos_token_id:
                break

        proposal_tokens = torch.cat(proposed_tokens, dim=0).reshape(1, -1)
        proposal_limit = proposal_tokens.shape[1]
        verified_input = torch.cat((generated, proposal_tokens), dim=1)
        target_logits = target.forward(verified_input)
        target_forwards += 1
        start = generated.shape[1] - 1
        expected = torch.argmax(target_logits[:, start : start + proposal_limit, :], dim=-1)

        mismatch = proposal_limit
        for index in range(proposal_limit):
            if int(proposal_tokens[0, index]) != int(expected[0, index]):
                mismatch = index
                break

        accepted_count += mismatch
        draft_count += proposal_limit
        if mismatch < proposal_limit:
            next_token = expected[:, mismatch]
            fallback_count += 1
            generated = torch.cat(
                (generated, proposal_tokens[:, :mismatch], next_token[:, None]), dim=1
            )
        else:
            generated = torch.cat((generated, proposal_tokens), dim=1)
            # The target forward already contains the proposal window. Its
            # final logit is the next target token, so use it without another
            # target call when room remains.
            if generated.shape[1] - input_ids.shape[1] < max_new_tokens and (
                eos_token_id is None or int(proposal_tokens[0, -1]) != eos_token_id
            ):
                next_token = torch.argmax(target_logits[:, -1, :], dim=-1)
                generated = torch.cat((generated, next_token[:, None]), dim=1)

        if eos_token_id is not None and int(generated[0, -1]) == eos_token_id:
            break

    return generated, SpeculativeStats(
        draft_tokens=draft_count,
        accepted_tokens=accepted_count,
        target_forwards=target_forwards,
        draft_forwards=draft_forwards,
        fallback_tokens=fallback_count,
    )


def _validate_inputs(
    input_ids: torch.Tensor,
    max_new_tokens: int,
    draft_tokens: int,
    sampler: Optional[Sampler],
) -> None:
    """Validate the intentionally narrow greedy phase contract."""

    if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] == 0:
        raise ValueError("input_ids must have shape (1, sequence_length) with a non-empty prompt")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be non-negative")
    if draft_tokens <= 0:
        raise ValueError("draft_tokens must be positive")
    if sampler is not None and sampler.strategy != "greedy":
        raise ValueError("speculative decoding currently supports greedy sampling only")

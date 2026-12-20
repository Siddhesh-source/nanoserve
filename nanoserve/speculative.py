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


LegacyPast = Tuple[Tuple[torch.Tensor, torch.Tensor], ...]


def speculative_generate(
    target: GreedyModel,
    draft: GreedyModel,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    draft_tokens: int = 4,
    eos_token_id: Optional[int] = None,
    sampler: Optional[Sampler] = None,
) -> Tuple[torch.Tensor, SpeculativeStats]:
    """Generate exact greedy output, using KV reuse when models support it."""

    _validate_inputs(input_ids, max_new_tokens, draft_tokens, sampler)
    if sampler is not None and sampler.strategy != "greedy":
        if _supports_kv_cache(target) and _supports_kv_cache(draft):
            return _speculative_generate_sampled_cached(
                target,
                draft,
                input_ids,
                max_new_tokens,
                draft_tokens,
                eos_token_id,
                sampler,
            )
        return _speculative_generate_sampled_uncached(
            target,
            draft,
            input_ids,
            max_new_tokens,
            draft_tokens,
            eos_token_id,
            sampler,
        )
    if _supports_kv_cache(target) and _supports_kv_cache(draft):
        return _speculative_generate_cached(
            target,
            draft,
            input_ids,
            max_new_tokens,
            draft_tokens,
            eos_token_id,
        )
    return _speculative_generate_uncached(
        target,
        draft,
        input_ids,
        max_new_tokens,
        draft_tokens,
        eos_token_id,
        sampler,
    )


def speculative_generate_with_cache(
    target: GreedyModel,
    draft: GreedyModel,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    draft_tokens: int = 4,
    eos_token_id: Optional[int] = None,
    sampler: Optional[Sampler] = None,
) -> Tuple[torch.Tensor, SpeculativeStats, LegacyPast]:
    """Generate exact output and return the target cache for the final output.

    This serving-engine variant exposes the target cache produced during
    verification so a scheduler can commit it directly to paged storage. It
    requires Hugging Face-style cached models because uncached models have no
    cache state that can be committed.
    """

    _validate_inputs(input_ids, max_new_tokens, draft_tokens, sampler)
    if max_new_tokens == 0:
        raise ValueError("cached speculative generation requires new tokens")
    if not (_supports_kv_cache(target) and _supports_kv_cache(draft)):
        raise TypeError("cached speculative generation requires KV-capable models")
    if sampler is not None and sampler.strategy != "greedy":
        return _speculative_generate_sampled_cached_state(
            target,
            draft,
            input_ids,
            max_new_tokens,
            draft_tokens,
            eos_token_id,
            sampler,
        )
    return _speculative_generate_cached_state(
        target,
        draft,
        input_ids,
        max_new_tokens,
        draft_tokens,
        eos_token_id,
    )


def _speculative_generate_uncached(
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
        sampler: Optional sampler. Greedy and probability-ratio sampling are
            supported. The latter preserves the target distribution.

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


def _speculative_generate_cached(
    target: GreedyModel,
    draft: GreedyModel,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    draft_tokens: int,
    eos_token_id: Optional[int],
) -> Tuple[torch.Tensor, SpeculativeStats]:
    """Run cached greedy speculation while hiding the target cache state."""

    generated, stats, _ = _speculative_generate_cached_state(
        target, draft, input_ids, max_new_tokens, draft_tokens, eos_token_id
    )
    return generated, stats


def _speculative_generate_cached_state(
    target: GreedyModel,
    draft: GreedyModel,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    draft_tokens: int,
    eos_token_id: Optional[int],
) -> Tuple[torch.Tensor, SpeculativeStats, LegacyPast]:
    """Run speculative decoding while retaining and rolling back KV caches."""

    generated = input_ids.clone()
    if max_new_tokens == 0:
        return generated, SpeculativeStats(0, 0, 0, 0, 0), ()

    target_logits, target_past = _cached_forward(target, generated, None)
    draft_logits, draft_past = _cached_forward(draft, generated, None)
    target_forwards = 1
    draft_forwards = 1
    draft_count = 0
    accepted_count = 0
    fallback_count = 0

    while generated.shape[1] - input_ids.shape[1] < max_new_tokens:
        remaining = max_new_tokens - (generated.shape[1] - input_ids.shape[1])
        proposal_limit = min(draft_tokens, remaining)
        base_length = generated.shape[1]
        base_draft_past = draft_past
        proposal = generated
        proposed_tokens = []

        for _ in range(proposal_limit):
            next_token = torch.argmax(draft_logits[:, -1, :], dim=-1)
            proposed_tokens.append(next_token)
            proposal = torch.cat((proposal, next_token[:, None]), dim=1)
            draft_logits, draft_past = _cached_forward(draft, next_token[:, None], draft_past)
            draft_forwards += 1
            if eos_token_id is not None and int(next_token.item()) == eos_token_id:
                break

        proposal_tokens = torch.cat(proposed_tokens, dim=0).reshape(1, -1)
        proposal_limit = proposal_tokens.shape[1]
        target_verify_logits, target_candidate_past = _cached_forward(
            target, proposal_tokens, target_past
        )
        target_forwards += 1
        expected_logits = torch.cat(
            (target_logits[:, -1:, :], target_verify_logits[:, :-1, :]), dim=1
        )
        expected = torch.argmax(expected_logits, dim=-1)
        mismatch = proposal_limit
        for index in range(proposal_limit):
            if int(proposal_tokens[0, index]) != int(expected[0, index]):
                mismatch = index
                break

        draft_count += proposal_limit
        accepted_count += mismatch
        if mismatch < proposal_limit:
            fallback = expected[:, mismatch]
            fallback_count += 1
            generated = torch.cat(
                (generated, proposal_tokens[:, :mismatch], fallback[:, None]), dim=1
            )
            target_past = _truncate_cache(target_past, base_length + mismatch)
            target_logits, target_past = _cached_forward(target, fallback[:, None], target_past)
            target_forwards += 1
            draft_past = _truncate_cache(base_draft_past, base_length + mismatch)
            draft_logits, draft_past = _cached_forward(draft, fallback[:, None], draft_past)
            draft_forwards += 1
        else:
            generated = torch.cat((generated, proposal_tokens), dim=1)
            target_past = target_candidate_past
            target_logits = target_verify_logits

        if eos_token_id is not None and int(generated[0, -1]) == eos_token_id:
            break

    return (
        generated,
        SpeculativeStats(
            draft_tokens=draft_count,
            accepted_tokens=accepted_count,
            target_forwards=target_forwards,
            draft_forwards=draft_forwards,
            fallback_tokens=fallback_count,
        ),
        target_past,
    )


def _speculative_generate_sampled_cached(
    target: GreedyModel,
    draft: GreedyModel,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    draft_tokens: int,
    eos_token_id: Optional[int],
    sampler: Sampler,
) -> Tuple[torch.Tensor, SpeculativeStats]:
    """Run cached sampling while hiding the target cache state."""

    generated, stats, _ = _speculative_generate_sampled_cached_state(
        target, draft, input_ids, max_new_tokens, draft_tokens, eos_token_id, sampler
    )
    return generated, stats


def _speculative_generate_sampled_cached_state(
    target: GreedyModel,
    draft: GreedyModel,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    draft_tokens: int,
    eos_token_id: Optional[int],
    sampler: Sampler,
) -> Tuple[torch.Tensor, SpeculativeStats, LegacyPast]:
    """Exact probability-ratio speculative sampling with KV rollback."""

    generated = input_ids.clone()
    if max_new_tokens == 0:
        return generated, SpeculativeStats(0, 0, 0, 0, 0), ()
    target_logits, target_past = _cached_forward(target, generated, None)
    draft_logits, draft_past = _cached_forward(draft, generated, None)
    target_forwards = draft_forwards = 1
    draft_count = accepted_count = fallback_count = 0

    while generated.shape[1] - input_ids.shape[1] < max_new_tokens:
        remaining = max_new_tokens - (generated.shape[1] - input_ids.shape[1])
        limit = min(draft_tokens, remaining)
        base_length = generated.shape[1]
        base_draft_past = draft_past
        proposal = generated
        proposed = []
        draft_distributions = []
        selected_q = []
        for _ in range(limit):
            q = _distribution(draft_logits[:, -1, :], sampler)
            token, probability = _sample_distribution(q)
            proposed.append(token)
            draft_distributions.append(q)
            selected_q.append(probability)
            proposal = torch.cat((proposal, token[:, None]), dim=1)
            draft_logits, draft_past = _cached_forward(draft, token[:, None], draft_past)
            draft_forwards += 1
            if eos_token_id is not None and int(token.item()) == eos_token_id:
                break

        proposal_tokens = torch.cat(proposed, dim=0).reshape(1, -1)
        limit = proposal_tokens.shape[1]
        target_verify_logits, target_candidate_past = _cached_forward(
            target, proposal_tokens, target_past
        )
        target_forwards += 1
        p_logits = torch.cat((target_logits[:, -1:, :], target_verify_logits[:, :-1, :]), dim=1)
        accepted = 0
        fallback = None
        for index in range(limit):
            p = _distribution(p_logits[:, index, :], sampler)
            selected_p = p.gather(-1, proposal_tokens[:, index, None]).squeeze(-1)
            ratio = torch.minimum(torch.ones_like(selected_p), selected_p / selected_q[index])
            if torch.rand((), device=proposal_tokens.device) <= ratio[0]:
                accepted += 1
                continue
            residual = torch.clamp(p - draft_distributions[index], min=0.0)
            residual = residual / residual.sum(dim=-1, keepdim=True).clamp_min(
                torch.finfo(residual.dtype).tiny
            )
            fallback, _ = _sample_distribution(residual)
            break

        draft_count += limit
        accepted_count += accepted
        if fallback is not None:
            fallback_count += 1
            generated = torch.cat(
                (generated, proposal_tokens[:, :accepted], fallback[:, None]), dim=1
            )
            target_past = _truncate_cache(target_past, base_length + accepted)
            target_logits, target_past = _cached_forward(target, fallback[:, None], target_past)
            target_forwards += 1
            draft_past = _truncate_cache(base_draft_past, base_length + accepted)
            draft_logits, draft_past = _cached_forward(draft, fallback[:, None], draft_past)
            draft_forwards += 1
        else:
            generated = torch.cat((generated, proposal_tokens), dim=1)
            target_past = target_candidate_past
            target_logits = target_verify_logits
            if generated.shape[1] - input_ids.shape[1] < max_new_tokens:
                extra_distribution = _distribution(target_logits[:, -1, :], sampler)
                extra, _ = _sample_distribution(extra_distribution)
                generated = torch.cat((generated, extra[:, None]), dim=1)
                target_logits, target_past = _cached_forward(target, extra[:, None], target_past)
                target_forwards += 1
                draft_logits, draft_past = _cached_forward(draft, extra[:, None], draft_past)
                draft_forwards += 1

        if eos_token_id is not None and int(generated[0, -1]) == eos_token_id:
            break

    return (
        generated,
        SpeculativeStats(
            draft_count, accepted_count, target_forwards, draft_forwards, fallback_count
        ),
        target_past,
    )


def _supports_kv_cache(model: GreedyModel) -> bool:
    """Return whether an object exposes a Hugging Face causal model wrapper."""

    return callable(getattr(model, "model", None)) and hasattr(model, "device")


def _cached_forward(
    model: GreedyModel, input_ids: torch.Tensor, past_key_values: Optional[object]
) -> Tuple[torch.Tensor, Tuple[Tuple[torch.Tensor, torch.Tensor], ...]]:
    """Run one cached Hugging Face forward and normalize its legacy cache."""

    underlying = getattr(model, "model")
    outputs = underlying(
        input_ids=input_ids,
        past_key_values=past_key_values,
        use_cache=True,
    )
    past = outputs.past_key_values
    if hasattr(past, "to_legacy_cache"):
        past = past.to_legacy_cache()
    if not isinstance(past, tuple):
        raise TypeError("speculative KV reuse requires a tuple-compatible Hugging Face cache")
    return outputs.logits, past


def _truncate_cache(
    past_key_values: Tuple[Tuple[torch.Tensor, torch.Tensor], ...], length: int
) -> Tuple[Tuple[torch.Tensor, torch.Tensor], ...]:
    """Keep the verified prefix of a legacy Hugging Face KV cache."""

    return tuple((key[..., :length, :], value[..., :length, :]) for key, value in past_key_values)


def _validate_inputs(
    input_ids: torch.Tensor,
    max_new_tokens: int,
    draft_tokens: int,
    sampler: Optional[Sampler],
) -> None:
    """Validate the single-request speculative decoding contract."""

    if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] == 0:
        raise ValueError("input_ids must have shape (1, sequence_length) with a non-empty prompt")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be non-negative")
    if draft_tokens <= 0:
        raise ValueError("draft_tokens must be positive")


def _distribution(logits: torch.Tensor, sampler: Sampler) -> torch.Tensor:
    """Convert logits to the exact distribution configured by ``sampler``."""

    temperature = sampler.temperature
    if temperature <= 0.0:
        raise ValueError("probabilistic speculative decoding requires temperature > 0")
    scaled = logits / temperature
    if sampler.strategy == "temperature":
        return torch.softmax(scaled, dim=-1)
    if sampler.strategy == "top_k":
        if sampler.top_k is None:
            raise ValueError("top_k must be configured")
        values, indices = torch.topk(scaled, min(sampler.top_k, scaled.shape[-1]), dim=-1)
        probabilities = torch.zeros_like(scaled)
        probabilities.scatter_(-1, indices, torch.softmax(values, dim=-1))
        return probabilities
    if sampler.strategy == "top_p":
        if sampler.top_p is None:
            raise ValueError("top_p must be configured")
        sorted_values, sorted_indices = torch.sort(scaled, descending=True, dim=-1)
        sorted_probabilities = torch.softmax(sorted_values, dim=-1)
        cumulative = torch.cumsum(sorted_probabilities, dim=-1)
        keep = cumulative - sorted_probabilities < sampler.top_p
        keep[..., 0] = True
        sorted_probabilities = torch.where(
            keep, sorted_probabilities, torch.zeros_like(sorted_probabilities)
        )
        sorted_probabilities = sorted_probabilities / sorted_probabilities.sum(dim=-1, keepdim=True)
        probabilities = torch.zeros_like(scaled)
        probabilities.scatter_(-1, sorted_indices, sorted_probabilities)
        return probabilities
    raise ValueError(f"unsupported probabilistic strategy: {sampler.strategy}")


def _sample_distribution(probabilities: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample one token and return its ID plus selected probability."""

    token = torch.multinomial(probabilities, num_samples=1).squeeze(-1)
    selected = probabilities.gather(-1, token[:, None]).squeeze(-1)
    return token, selected


def _speculative_generate_sampled_uncached(
    target: GreedyModel,
    draft: GreedyModel,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    draft_tokens: int,
    eos_token_id: Optional[int],
    sampler: Sampler,
) -> Tuple[torch.Tensor, SpeculativeStats]:
    """Exact probability-ratio speculative sampling without a KV interface."""

    generated = input_ids.clone()
    draft_count = accepted_count = target_forwards = draft_forwards = fallback_count = 0
    while generated.shape[1] - input_ids.shape[1] < max_new_tokens:
        remaining = max_new_tokens - (generated.shape[1] - input_ids.shape[1])
        limit = min(draft_tokens, remaining)
        proposal = generated
        proposed = []
        draft_distributions = []
        selected_q = []
        for _ in range(limit):
            draft_logits = draft.forward(proposal)
            draft_forwards += 1
            q = _distribution(draft_logits[:, -1, :], sampler)
            token, probability = _sample_distribution(q)
            proposed.append(token)
            draft_distributions.append(q)
            selected_q.append(probability)
            proposal = torch.cat((proposal, token[:, None]), dim=1)
            if eos_token_id is not None and int(token.item()) == eos_token_id:
                break
        proposal_tokens = torch.cat(proposed, dim=0).reshape(1, -1)
        limit = proposal_tokens.shape[1]
        target_logits = target.forward(torch.cat((generated, proposal_tokens), dim=1))
        target_forwards += 1
        p_logits = torch.cat(
            (
                target_logits[:, generated.shape[1] - 1 : generated.shape[1], :],
                target_logits[:, generated.shape[1] : generated.shape[1] + limit - 1, :],
            ),
            dim=1,
        )
        accepted = 0
        fallback = None
        for index in range(limit):
            p = _distribution(p_logits[:, index, :], sampler)
            ratio = torch.minimum(
                torch.ones_like(selected_q[index]),
                p.gather(-1, proposal_tokens[:, index, None]).squeeze(-1) / selected_q[index],
            )
            if torch.rand((), device=proposal_tokens.device) <= ratio[0]:
                accepted += 1
                continue
            residual = torch.clamp(p - draft_distributions[index], min=0.0)
            residual = residual / residual.sum(dim=-1, keepdim=True).clamp_min(
                torch.finfo(residual.dtype).tiny
            )
            fallback, _ = _sample_distribution(residual)
            break
        draft_count += limit
        accepted_count += accepted
        if fallback is not None:
            fallback_count += 1
            generated = torch.cat(
                (generated, proposal_tokens[:, :accepted], fallback[:, None]), dim=1
            )
        else:
            generated = torch.cat((generated, proposal_tokens), dim=1)
            if generated.shape[1] - input_ids.shape[1] < max_new_tokens:
                extra = _distribution(target_logits[:, -1, :], sampler)
                extra, _ = _sample_distribution(extra)
                generated = torch.cat((generated, extra[:, None]), dim=1)
        if eos_token_id is not None and int(generated[0, -1]) == eos_token_id:
            break
    return generated, SpeculativeStats(
        draft_count, accepted_count, target_forwards, draft_forwards, fallback_count
    )

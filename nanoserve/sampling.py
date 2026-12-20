"""Sampling strategies for token generation.

This module implements:
- Greedy decoding (argmax)
- Temperature sampling
- Top-p (nucleus) sampling
- Top-k sampling
"""

from typing import Optional
import torch
import torch.nn.functional as F


def _validate_temperature(temperature: float) -> None:
    """Validate a temperature used by a stochastic sampler."""
    if not torch.isfinite(torch.tensor(temperature)):
        raise ValueError(f"temperature must be finite, got {temperature}")


def _sample_from_logits(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Sample from logits, treating non-positive temperature as greedy decoding."""
    _validate_temperature(temperature)
    if temperature <= 0.0:
        return greedy_sample(logits)
    probabilities = F.softmax(logits / temperature, dim=-1)
    return torch.multinomial(probabilities, num_samples=1).squeeze(-1)


def greedy_sample(logits: torch.Tensor) -> torch.Tensor:
    """Greedy sampling: select token with highest probability.

    Args:
        logits: Logits tensor, shape (batch_size, vocab_size) or (vocab_size,)

    Returns:
        Selected token IDs, shape matches input batch dimension
    """
    return torch.argmax(logits, dim=-1)


def sample_with_temperature(
    logits: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Sample with temperature scaling.

    Args:
        logits: Logits tensor, shape (batch_size, vocab_size) or (vocab_size,)
        temperature: Sampling temperature (higher = more random, lower = more
            deterministic)
            - temperature = 0.0 is equivalent to greedy
            - temperature = 1.0 is unmodified distribution
            - temperature > 1.0 makes distribution more uniform
            - temperature < 1.0 makes distribution more peaked

    Returns:
        Sampled token IDs, shape matches input batch dimension
    """
    return _sample_from_logits(logits, temperature)


def top_k_sampling(
    logits: torch.Tensor,
    k: int,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Top-k sampling: sample from k most likely tokens.

    Args:
        logits: Logits tensor, shape (batch_size, vocab_size) or (vocab_size,)
        k: Number of top tokens to consider
        temperature: Sampling temperature

    Returns:
        Sampled token IDs, shape matches input batch dimension
    """
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    _validate_temperature(temperature)
    if temperature <= 0.0:
        return greedy_sample(logits)

    # Get top-k logits and indices
    top_k_logits, top_k_indices = torch.topk(logits, k=min(k, logits.size(-1)), dim=-1)

    # Apply temperature and sample from top-k
    sampled_indices = _sample_from_logits(top_k_logits, temperature)

    # Map back to original vocabulary indices
    if logits.dim() == 1:
        return top_k_indices[sampled_indices]
    else:
        return top_k_indices.gather(-1, sampled_indices.unsqueeze(-1)).squeeze(-1)


def top_p_sampling(
    logits: torch.Tensor,
    p: float,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Top-p (nucleus) sampling: sample from smallest set with cumulative probability
    >= p.

    Args:
        logits: Logits tensor, shape (batch_size, vocab_size) or (vocab_size,)
        p: Cumulative probability threshold (0.0 to 1.0)
        temperature: Sampling temperature

    Returns:
        Sampled token IDs, shape matches input batch dimension
    """
    if not 0.0 < p <= 1.0:
        raise ValueError(f"p must be in (0.0, 1.0], got {p}")
    _validate_temperature(temperature)
    if temperature <= 0.0:
        return greedy_sample(logits)

    # Sort by probability (descending)
    probs = F.softmax(logits / temperature, dim=-1)
    sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)

    # Compute cumulative probabilities
    cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

    # Keep the token that crosses p, then discard the remaining tail.
    if cumulative_probs.dim() == 1:
        cutoff_mask = cumulative_probs - sorted_probs < p
        cutoff_mask[0] = True
    else:
        cutoff_mask = cumulative_probs - sorted_probs < p
        cutoff_mask[:, 0] = True

    # Zero out probabilities beyond cutoff
    filtered_probs = sorted_probs.clone()
    filtered_probs[~cutoff_mask] = 0.0

    # Renormalize
    filtered_probs = filtered_probs / filtered_probs.sum(dim=-1, keepdim=True)

    # Sample from filtered distribution
    sampled_sorted_indices = torch.multinomial(filtered_probs, num_samples=1).squeeze(-1)

    # Map back to original vocabulary indices
    if logits.dim() == 1:
        return sorted_indices[sampled_sorted_indices]
    else:
        return sorted_indices.gather(-1, sampled_sorted_indices.unsqueeze(-1)).squeeze(-1)


class Sampler:
    """Unified sampler with configurable strategies."""

    def __init__(
        self,
        strategy: str = "greedy",
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
    ):
        """Initialize sampler.

        Args:
            strategy: Sampling strategy ("greedy", "temperature", "top_k", "top_p")
            temperature: Sampling temperature (applies to all non-greedy strategies)
            top_k: Number of top tokens for top-k sampling
            top_p: Cumulative probability threshold for top-p sampling

        Raises:
            ValueError: If strategy is invalid or parameters are incompatible
        """
        valid_strategies = {"greedy", "temperature", "top_k", "top_p"}
        if strategy not in valid_strategies:
            raise ValueError(f"Invalid strategy '{strategy}'. Must be one of {valid_strategies}")

        if strategy == "top_k" and top_k is None:
            raise ValueError("top_k sampling requires top_k parameter")

        if strategy == "top_p" and top_p is None:
            raise ValueError("top_p sampling requires top_p parameter")

        self.strategy = strategy
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p

    def sample(self, logits: torch.Tensor) -> torch.Tensor:
        """Sample next token using configured strategy.

        Args:
            logits: Logits tensor, shape (batch_size, vocab_size) or (vocab_size,)

        Returns:
            Sampled token IDs
        """
        if self.strategy == "greedy":
            return greedy_sample(logits)
        elif self.strategy == "temperature":
            return sample_with_temperature(logits, self.temperature)
        elif self.strategy == "top_k":
            if self.top_k is None:
                raise ValueError("top_k must be configured for top_k sampling")
            return top_k_sampling(logits, self.top_k, self.temperature)
        elif self.strategy == "top_p":
            if self.top_p is None:
                raise ValueError("top_p must be configured for top_p sampling")
            return top_p_sampling(logits, self.top_p, self.temperature)
        else:
            raise ValueError(f"Unknown strategy: {self.strategy}")

    def __repr__(self) -> str:
        """String representation."""
        params = [f"strategy='{self.strategy}'"]
        if self.strategy != "greedy":
            params.append(f"temperature={self.temperature}")
        if self.strategy == "top_k":
            params.append(f"top_k={self.top_k}")
        if self.strategy == "top_p":
            params.append(f"top_p={self.top_p}")
        return f"Sampler({', '.join(params)})"

"""Tests for sampling strategies."""

import pytest
import torch
from nanoserve.sampling import (
    greedy_sample,
    sample_with_temperature,
    top_k_sampling,
    top_p_sampling,
    Sampler,
)


class TestGreedySampling:
    """Test greedy sampling."""

    def test_greedy_1d(self):
        """Test greedy sampling with 1D logits."""
        logits = torch.tensor([0.1, 0.9, 0.3])
        token = greedy_sample(logits)
        assert token.item() == 1  # Index of max value

    def test_greedy_2d(self):
        """Test greedy sampling with batch."""
        logits = torch.tensor([[0.1, 0.9, 0.3], [0.5, 0.2, 0.8]])
        tokens = greedy_sample(logits)
        assert tokens.tolist() == [1, 2]

    def test_greedy_deterministic(self):
        """Test greedy sampling is deterministic."""
        logits = torch.randn(100)
        token1 = greedy_sample(logits)
        token2 = greedy_sample(logits)
        assert token1.item() == token2.item()


class TestTemperatureSampling:
    """Test temperature sampling."""

    def test_temperature_zero_is_greedy(self):
        """Test temperature=0 gives greedy behavior."""
        logits = torch.tensor([0.1, 0.9, 0.3])
        token = sample_with_temperature(logits, temperature=0.0)
        assert token.item() == 1

    def test_temperature_one(self):
        """Test temperature=1 samples from unmodified distribution."""
        torch.manual_seed(42)
        logits = torch.tensor([1.0, 2.0, 3.0])
        token = sample_with_temperature(logits, temperature=1.0)
        assert 0 <= token.item() < 3

    def test_temperature_low_vs_high(self):
        """Test low temperature is more deterministic than high."""
        torch.manual_seed(42)
        logits = torch.randn(1000)

        # Low temperature should concentrate on max
        low_temp_tokens = [
            sample_with_temperature(logits, temperature=0.1).item() for _ in range(100)
        ]
        # High temperature should be more spread out
        high_temp_tokens = [
            sample_with_temperature(logits, temperature=2.0).item() for _ in range(100)
        ]

        low_unique = len(set(low_temp_tokens))
        high_unique = len(set(high_temp_tokens))

        assert high_unique > low_unique

    def test_temperature_batch(self):
        """Test temperature sampling with batch."""
        torch.manual_seed(42)
        logits = torch.randn(3, 100)
        tokens = sample_with_temperature(logits, temperature=1.0)
        assert tokens.shape == (3,)


class TestTopKSampling:
    """Test top-k sampling."""

    def test_top_k_basic(self):
        """Test top-k sampling."""
        torch.manual_seed(42)
        logits = torch.tensor([0.1, 0.9, 0.3, 0.5, 0.7])
        token = top_k_sampling(logits, k=2, temperature=1.0)
        # Should sample from indices 1 or 4 (highest two)
        assert token.item() in [1, 4]

    def test_top_k_one_is_greedy(self):
        """Test k=1 gives greedy behavior."""
        logits = torch.tensor([0.1, 0.9, 0.3])
        token = top_k_sampling(logits, k=1, temperature=1.0)
        assert token.item() == 1

    def test_top_k_invalid(self):
        """Test invalid k raises ValueError."""
        logits = torch.tensor([0.1, 0.9])
        with pytest.raises(ValueError, match="k must be positive"):
            top_k_sampling(logits, k=0, temperature=1.0)

    def test_top_k_zero_temperature_is_greedy(self):
        """Test top-k follows the documented zero-temperature behavior."""
        logits = torch.tensor([0.1, 0.9, 0.3])
        assert top_k_sampling(logits, k=2, temperature=0.0).item() == 1

    def test_top_k_larger_than_vocab(self):
        """Test k larger than vocab size."""
        torch.manual_seed(42)
        logits = torch.tensor([0.1, 0.9, 0.3])
        token = top_k_sampling(logits, k=100, temperature=1.0)
        assert 0 <= token.item() < 3

    def test_top_k_batch(self):
        """Test top-k sampling with batch."""
        torch.manual_seed(42)
        logits = torch.randn(3, 100)
        tokens = top_k_sampling(logits, k=10, temperature=1.0)
        assert tokens.shape == (3,)


class TestTopPSampling:
    """Test top-p (nucleus) sampling."""

    def test_top_p_basic(self):
        """Test top-p sampling."""
        torch.manual_seed(42)
        # Create distribution where top 2 tokens sum to > 0.9
        logits = torch.tensor([10.0, 9.0, 1.0, 1.0, 1.0])
        token = top_p_sampling(logits, p=0.9, temperature=1.0)
        # Should sample from top 2 indices
        assert token.item() in [0, 1]

    def test_top_p_one_keeps_all(self):
        """Test p=1.0 keeps all tokens."""
        torch.manual_seed(42)
        logits = torch.randn(100)
        token = top_p_sampling(logits, p=1.0, temperature=1.0)
        assert 0 <= token.item() < 100

    def test_top_p_invalid(self):
        """Test invalid p raises ValueError."""
        logits = torch.tensor([0.1, 0.9])
        with pytest.raises(ValueError, match="p must be in"):
            top_p_sampling(logits, p=0.0, temperature=1.0)
        with pytest.raises(ValueError, match="p must be in"):
            top_p_sampling(logits, p=1.5, temperature=1.0)

    def test_top_p_always_includes_top(self):
        """Test top-p always includes top token."""
        torch.manual_seed(42)
        logits = torch.tensor([10.0, 1.0, 1.0])
        # Even with very small p, should include top token
        for _ in range(10):
            token = top_p_sampling(logits, p=0.01, temperature=1.0)
            assert token.item() == 0  # Always top token due to low p

    def test_top_p_zero_temperature_is_greedy(self):
        """Test top-p follows the documented zero-temperature behavior."""
        logits = torch.tensor([0.1, 0.9, 0.3])
        assert top_p_sampling(logits, p=0.9, temperature=0.0).item() == 1

    def test_top_p_batch(self):
        """Test top-p sampling with batch."""
        torch.manual_seed(42)
        logits = torch.randn(3, 100)
        tokens = top_p_sampling(logits, p=0.9, temperature=1.0)
        assert tokens.shape == (3,)


class TestSamplerClass:
    """Test Sampler class."""

    def test_sampler_greedy(self):
        """Test Sampler with greedy strategy."""
        sampler = Sampler(strategy="greedy")
        logits = torch.tensor([0.1, 0.9, 0.3])
        token = sampler.sample(logits)
        assert token.item() == 1

    def test_sampler_temperature(self):
        """Test Sampler with temperature strategy."""
        torch.manual_seed(42)
        sampler = Sampler(strategy="temperature", temperature=1.0)
        logits = torch.randn(100)
        token = sampler.sample(logits)
        assert 0 <= token.item() < 100

    def test_sampler_top_k(self):
        """Test Sampler with top-k strategy."""
        torch.manual_seed(42)
        sampler = Sampler(strategy="top_k", top_k=5, temperature=1.0)
        logits = torch.randn(100)
        token = sampler.sample(logits)
        assert 0 <= token.item() < 100

    def test_sampler_top_p(self):
        """Test Sampler with top-p strategy."""
        torch.manual_seed(42)
        sampler = Sampler(strategy="top_p", top_p=0.9, temperature=1.0)
        logits = torch.randn(100)
        token = sampler.sample(logits)
        assert 0 <= token.item() < 100

    def test_sampler_invalid_strategy(self):
        """Test invalid strategy raises ValueError."""
        with pytest.raises(ValueError, match="Invalid strategy"):
            Sampler(strategy="invalid")

    def test_sampler_top_k_missing_param(self):
        """Test top-k without k parameter raises ValueError."""
        with pytest.raises(ValueError, match="requires top_k parameter"):
            Sampler(strategy="top_k")

    def test_sampler_top_p_missing_param(self):
        """Test top-p without p parameter raises ValueError."""
        with pytest.raises(ValueError, match="requires top_p parameter"):
            Sampler(strategy="top_p")

    def test_sampler_repr(self):
        """Test Sampler string representation."""
        sampler = Sampler(strategy="greedy")
        assert "greedy" in repr(sampler)

        sampler = Sampler(strategy="top_k", top_k=5, temperature=0.8)
        repr_str = repr(sampler)
        assert "top_k" in repr_str
        assert "5" in repr_str
        assert "0.8" in repr_str

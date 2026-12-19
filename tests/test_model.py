"""Tests for model loading and forward pass."""

import pytest
import torch
from nanoserve.model import ModelLoader, Model, load_model


# Use a tiny model for fast CPU testing
TEST_MODEL = "hf-internal-testing/tiny-random-GPTNeoXForCausalLM"


class TestModelLoader:
    """Test ModelLoader class."""

    def test_init(self):
        """Test ModelLoader initialization."""
        loader = ModelLoader(TEST_MODEL, device="cpu")
        assert loader.model_name == TEST_MODEL
        assert loader.device == "cpu"
        assert loader.model is None
        assert loader.tokenizer is None

    def test_load_model(self):
        """Test loading a model from Hugging Face."""
        loader = ModelLoader(TEST_MODEL, device="cpu", dtype=torch.float32)
        model, tokenizer, config = loader.load()

        assert model is not None
        assert tokenizer is not None
        assert config is not None
        assert model.training is False  # Should be in eval mode

    def test_load_invalid_model(self):
        """Test loading an invalid model raises ValueError."""
        loader = ModelLoader("invalid/nonexistent-model", device="cpu")
        with pytest.raises(ValueError, match="Failed to load model"):
            loader.load()

    def test_get_model_info(self):
        """Test getting model information."""
        loader = ModelLoader(TEST_MODEL, device="cpu")
        loader.load()
        info = loader.get_model_info()

        assert "model_name" in info
        assert "architecture" in info
        assert "num_parameters" in info
        assert "vocab_size" in info
        assert info["model_name"] == TEST_MODEL
        assert isinstance(info["num_parameters"], int)
        assert info["num_parameters"] > 0

    def test_get_model_info_before_load(self):
        """Test get_model_info raises RuntimeError if model not loaded."""
        loader = ModelLoader(TEST_MODEL, device="cpu")
        with pytest.raises(RuntimeError, match="Model not loaded"):
            loader.get_model_info()


class TestModel:
    """Test Model class."""

    @pytest.fixture
    def model(self):
        """Fixture providing loaded model."""
        return load_model(TEST_MODEL, device="cpu")

    def test_forward(self, model):
        """Test forward pass."""
        input_ids = torch.tensor([[1, 2, 3, 4]])
        logits = model.forward(input_ids)

        assert logits.shape[0] == 1  # batch size
        assert logits.shape[1] == 4  # sequence length
        assert logits.shape[2] == model.config.vocab_size
        assert logits.dtype == torch.float32

    def test_forward_with_attention_mask(self, model):
        """Test forward pass with attention mask."""
        input_ids = torch.tensor([[1, 2, 3, 0]])
        attention_mask = torch.tensor([[1, 1, 1, 0]])
        logits = model.forward(input_ids, attention_mask=attention_mask)

        assert logits.shape == (1, 4, model.config.vocab_size)

    def test_encode(self, model):
        """Test text encoding."""
        text = "Hello world"
        input_ids = model.encode(text)

        assert isinstance(input_ids, torch.Tensor)
        assert input_ids.dim() == 2  # (1, seq_len)
        assert input_ids.shape[0] == 1
        assert input_ids.shape[1] > 0

    def test_decode(self, model):
        """Test token ID decoding."""
        # Encode then decode should be roundtrip-ish
        # (may not be exact due to tokenizer behavior)
        text = "Hello"
        input_ids = model.encode(text)
        decoded = model.decode(input_ids[0])

        assert isinstance(decoded, str)
        assert len(decoded) > 0

    def test_decode_from_list(self, model):
        """Test decoding from list of IDs."""
        token_ids = [1, 2, 3]
        decoded = model.decode(token_ids)
        assert isinstance(decoded, str)

    def test_generate_defaults_to_greedy(self, model):
        """Test autoregressive generation appends the requested number of tokens."""
        prompt = model.encode("Hello world")
        generated = model.generate(prompt, max_new_tokens=3)
        assert generated.shape == (1, prompt.shape[1] + 3)

    def test_generate_rejects_invalid_input(self, model):
        """Test generation validates the prompt tensor shape and token count."""
        with pytest.raises(ValueError, match="input_ids must have shape"):
            model.generate(torch.tensor([1, 2, 3]), max_new_tokens=1)
        with pytest.raises(ValueError, match="max_new_tokens"):
            model.generate(model.encode("Hello"), max_new_tokens=-1)


class TestLoadModelFunction:
    """Test load_model convenience function."""

    def test_load_model(self):
        """Test load_model returns Model instance."""
        model = load_model(TEST_MODEL, device="cpu")
        assert isinstance(model, Model)
        assert model.device == "cpu"

    def test_load_model_dtype(self):
        """Test load_model with specific dtype."""
        model = load_model(TEST_MODEL, device="cpu", dtype=torch.float32)
        assert isinstance(model, Model)
        # Check first parameter dtype
        first_param = next(model.model.parameters())
        assert first_param.dtype == torch.float32

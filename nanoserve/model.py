"""Model loading and forward pass implementation.

This module handles:
- Loading Hugging Face model weights
- Model architecture initialization
- Forward pass execution
- Token generation (greedy and sampling)
"""

from typing import Optional, Union
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig


class ModelLoader:
    """Loads and manages Hugging Face causal language models."""

    def __init__(
        self,
        model_name: str,
        device: str = "cpu",
        dtype: torch.dtype = torch.float32,
    ):
        """Initialize model loader.

        Args:
            model_name: Hugging Face model identifier (e.g., "TinyLlama/TinyLlama-1.1B-Chat-v1.0")
            device: Device to load model on ("cpu" or "cuda")
            dtype: Model dtype (torch.float32, torch.float16, etc.)
        """
        self.model_name = model_name
        self.device = device
        self.dtype = dtype
        self.model: Optional[nn.Module] = None
        self.tokenizer: Optional[AutoTokenizer] = None
        self.config: Optional[AutoConfig] = None

    def load(self) -> tuple[nn.Module, AutoTokenizer, AutoConfig]:
        """Load model, tokenizer, and config from Hugging Face Hub.

        Returns:
            Tuple of (model, tokenizer, config)

        Raises:
            ValueError: If model loading fails
        """
        try:
            # Load config first to validate model
            self.config = AutoConfig.from_pretrained(self.model_name)

            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                trust_remote_code=False,  # Security: don't execute remote code
            )

            # Ensure tokenizer has pad token
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

            # Load model weights
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                config=self.config,
                torch_dtype=self.dtype,
                trust_remote_code=False,
            )

            # Move to device and set to eval mode
            self.model = self.model.to(self.device)
            self.model.eval()

            return self.model, self.tokenizer, self.config

        except Exception as e:
            raise ValueError(f"Failed to load model {self.model_name}: {e}") from e

    def get_model_info(self) -> dict:
        """Get model information.

        Returns:
            Dictionary with model metadata

        Raises:
            RuntimeError: If model not loaded
        """
        if self.model is None or self.config is None:
            raise RuntimeError("Model not loaded. Call load() first.")

        num_params = sum(p.numel() for p in self.model.parameters())

        return {
            "model_name": self.model_name,
            "architecture": self.config.model_type,
            "num_parameters": num_params,
            "num_parameters_human": f"{num_params / 1e9:.2f}B",
            "vocab_size": self.config.vocab_size,
            "hidden_size": self.config.hidden_size,
            "num_layers": self.config.num_hidden_layers,
            "num_attention_heads": self.config.num_attention_heads,
            "device": self.device,
            "dtype": str(self.dtype),
        }


class Model:
    """Wrapper for model inference."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer: AutoTokenizer,
        config: AutoConfig,
        device: str = "cpu",
    ):
        """Initialize model wrapper.

        Args:
            model: Loaded PyTorch model
            tokenizer: Tokenizer for the model
            config: Model configuration
            device: Device model is on
        """
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.device = device

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Execute forward pass through the model.

        Args:
            input_ids: Token IDs, shape (batch_size, seq_len)
            attention_mask: Attention mask, shape (batch_size, seq_len)

        Returns:
            Logits tensor, shape (batch_size, seq_len, vocab_size)
        """
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,  # Don't use KV cache yet (will implement in feature 2)
        )
        return outputs.logits

    def encode(self, text: str) -> torch.Tensor:
        """Tokenize text to input IDs.

        Args:
            text: Input text string

        Returns:
            Token IDs tensor, shape (1, seq_len)
        """
        encoded = self.tokenizer.encode(text, return_tensors="pt")
        return encoded.to(self.device)

    def decode(self, token_ids: Union[list[int], torch.Tensor]) -> str:
        """Decode token IDs to text.

        Args:
            token_ids: Token IDs (list or tensor)

        Returns:
            Decoded text string
        """
        if isinstance(token_ids, torch.Tensor):
            token_ids = token_ids.cpu().tolist()
        return self.tokenizer.decode(token_ids, skip_special_tokens=True)


def load_model(
    model_name: str,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> Model:
    """Convenience function to load a model.

    Args:
        model_name: Hugging Face model identifier
        device: Device to load on
        dtype: Model dtype

    Returns:
        Model instance ready for inference
    """
    loader = ModelLoader(model_name, device, dtype)
    model, tokenizer, config = loader.load()
    return Model(model, tokenizer, config, device)

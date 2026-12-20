"""Portable weight-only quantization utilities.

The implementation deliberately keeps the quantized representation simple and
backend-independent.  Each linear layer stores int8 weights and one float32
scale per output channel; the reference forward path dequantizes the weights
before calling :func:`torch.nn.functional.linear`.
"""

from dataclasses import dataclass, field
from fnmatch import fnmatch
from typing import Iterable, Optional, Tuple, cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class QuantizationConfig:
    """Configuration for portable weight-only quantization.

    Args:
        bits: Quantized weight width. The portable backend currently supports
            only signed int8 weights.
        exclude_patterns: Unix-style patterns matched against module names.
            Matching modules are left in their original floating-point form.
    """

    bits: int = 8
    exclude_patterns: Tuple[str, ...] = field(default=("lm_head", "embed_out"))

    def __post_init__(self) -> None:
        """Validate configuration at construction time."""
        if self.bits != 8:
            raise ValueError("portable weight-only quantization supports bits=8 only")


@dataclass(frozen=True)
class QuantizationStats:
    """Accounting returned after a model transformation."""

    layers_quantized: int
    original_bytes: int
    quantized_bytes: int

    @property
    def compression_ratio(self) -> float:
        """Return original bytes divided by quantized bytes."""
        if self.quantized_bytes == 0:
            return 1.0
        return self.original_bytes / self.quantized_bytes

    @property
    def bytes_saved(self) -> int:
        """Return the estimated reduction in parameter storage."""
        return self.original_bytes - self.quantized_bytes


class QuantizedLinear(nn.Module):
    """Linear layer with per-output-channel int8 weights.

    This is a correctness-first reference implementation. It stores compact
    weights, but dequantizes them on every forward call. A fused accelerator
    backend can later implement the same representation without changing the
    public quantization API.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        qweight: Tensor,
        scale: Tensor,
        bias: Optional[Tensor],
    ) -> None:
        """Create a quantized linear layer from already-quantized tensors."""
        super().__init__()
        if qweight.shape != (out_features, in_features) or qweight.dtype != torch.int8:
            raise ValueError("qweight must be int8 with shape (out_features, in_features)")
        if scale.shape != (out_features,) or scale.dtype != torch.float32:
            raise ValueError("scale must be float32 with one value per output channel")
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer("qweight", qweight.contiguous())
        self.register_buffer("scale", scale.contiguous())
        if bias is not None:
            self.bias = nn.Parameter(bias.detach().clone())
        else:
            self.register_parameter("bias", None)

    @classmethod
    def from_linear(cls, layer: nn.Linear) -> "QuantizedLinear":
        """Create an int8 layer using symmetric per-output-channel scaling."""
        if not layer.weight.is_floating_point():
            raise ValueError("only floating-point linear weights can be quantized")
        weight = layer.weight.detach().float()
        max_abs = weight.abs().amax(dim=1)
        scale = torch.clamp(max_abs / 127.0, min=torch.finfo(torch.float32).tiny)
        qweight = torch.round(weight / scale.unsqueeze(1)).clamp(-127, 127).to(torch.int8)
        return cls(
            layer.in_features,
            layer.out_features,
            qweight.to(layer.weight.device),
            scale.to(layer.weight.device),
            cast(Optional[Tensor], layer.bias),
        )

    def dequantized_weight(self, dtype: torch.dtype) -> Tensor:
        """Materialize the floating-point weight used by the reference path."""
        qweight = cast(Tensor, self.qweight)
        scale = cast(Tensor, self.scale)
        return qweight.to(dtype=dtype) * scale.to(dtype=dtype).unsqueeze(1)

    def forward(self, input: Tensor) -> Tensor:
        """Apply the quantized linear transformation."""
        weight = self.dequantized_weight(input.dtype)
        bias_value = cast(Optional[Tensor], self.bias)
        bias = None if bias_value is None else bias_value.to(dtype=input.dtype)
        return F.linear(input, weight, bias)

    def extra_repr(self) -> str:
        """Describe layer dimensions and representation."""
        return f"in_features={self.in_features}, out_features={self.out_features}, bits=8"


def _matches(name: str, patterns: Iterable[str]) -> bool:
    """Return whether a module name matches one configured exclusion pattern."""
    return any(fnmatch(name, pattern) for pattern in patterns)


def quantize_model(
    model: nn.Module,
    config: Optional[QuantizationConfig] = None,
) -> QuantizationStats:
    """Replace eligible linear layers in ``model`` in place.

    Args:
        model: Model whose floating-point linear layers should be replaced.
        config: Quantization settings. Defaults to portable int8 quantization.

    Returns:
        Storage accounting for the layers replaced by this call.
    """
    config = config or QuantizationConfig()
    if isinstance(model, nn.Linear):
        raise ValueError(
            "model root cannot be replaced in place; wrap the linear layer in a module"
        )
    original_bytes = 0
    quantized_bytes = 0
    layers_quantized = 0

    def visit(parent: nn.Module, prefix: str) -> None:
        nonlocal original_bytes, quantized_bytes, layers_quantized
        for child_name, child in list(parent.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if isinstance(child, nn.Linear) and not _matches(full_name, config.exclude_patterns):
                if not child.weight.is_floating_point():
                    continue
                replacement = QuantizedLinear.from_linear(child)
                original_bytes += child.weight.numel() * child.weight.element_size()
                child_bias = cast(Optional[Tensor], child.bias)
                if child_bias is not None:
                    original_bytes += child_bias.numel() * child_bias.element_size()
                replacement_qweight = cast(Tensor, replacement.qweight)
                replacement_scale = cast(Tensor, replacement.scale)
                quantized_bytes += replacement_qweight.numel() * replacement_qweight.element_size()
                quantized_bytes += replacement_scale.numel() * replacement_scale.element_size()
                replacement_bias = cast(Optional[Tensor], replacement.bias)
                if replacement_bias is not None:
                    quantized_bytes += replacement_bias.numel() * replacement_bias.element_size()
                setattr(parent, child_name, replacement)
                layers_quantized += 1
            else:
                visit(child, full_name)

    visit(model, "")
    return QuantizationStats(layers_quantized, original_bytes, quantized_bytes)

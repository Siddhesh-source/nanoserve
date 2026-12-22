"""Portable weight-only quantization utilities.

The implementation stores int8 weights and one float32 scale per output
channel. The reference path dequantizes weights; the opt-in CUDA backend uses
integer GEMM with per-token activation scales.
"""

from dataclasses import dataclass, field
from fnmatch import fnmatch
from typing import Iterable, Optional, Tuple, cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F

_MIN_INT8_GEMM_ROWS = 32


@dataclass(frozen=True)
class QuantizationConfig:
    """Configuration for portable weight-only quantization.

    Args:
        bits: Quantized weight width. The portable backend currently supports
            only signed int8 weights.
        exclude_patterns: Unix-style patterns matched against module names.
            Matching modules are left in their original floating-point form.
        backend: Execution backend, either ``reference`` or ``int8_gemm``.
    """

    bits: int = 8
    exclude_patterns: Tuple[str, ...] = field(default=("lm_head", "embed_out"))
    backend: str = "reference"

    def __post_init__(self) -> None:
        """Validate configuration at construction time."""
        if self.bits != 8:
            raise ValueError("portable weight-only quantization supports bits=8 only")
        if self.backend not in {"reference", "int8_gemm", "bitsandbytes"}:
            raise ValueError("backend must be 'reference', 'int8_gemm', or 'bitsandbytes'")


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
        backend: str = "reference",
    ) -> None:
        """Create a quantized linear layer from already-quantized tensors."""
        super().__init__()
        if (
            qweight.ndim != 2
            or qweight.shape[0] < out_features
            or qweight.shape[1] < in_features
            or qweight.dtype != torch.int8
        ):
            raise ValueError("qweight must be int8 with at least (out_features, in_features) shape")
        if scale.shape != (out_features,) or scale.dtype != torch.float32:
            raise ValueError("scale must be float32 with one value per output channel")
        if backend not in {"reference", "int8_gemm", "bitsandbytes"}:
            raise ValueError("backend must be 'reference', 'int8_gemm', or 'bitsandbytes'")
        self.in_features = in_features
        self.out_features = out_features
        self.backend = backend
        self.register_buffer("qweight", qweight.contiguous())
        self.register_buffer("scale", scale.contiguous())
        if bias is not None:
            self.bias = nn.Parameter(bias.detach().clone())
        else:
            self.register_parameter("bias", None)

    @classmethod
    def from_linear(cls, layer: nn.Linear, backend: str = "reference") -> "QuantizedLinear":
        """Create an int8 layer using symmetric per-output-channel scaling."""
        if not layer.weight.is_floating_point():
            raise ValueError("only floating-point linear weights can be quantized")
        weight = layer.weight.detach().float()
        max_abs = weight.abs().amax(dim=1)
        scale = torch.clamp(max_abs / 127.0, min=torch.finfo(torch.float32).tiny)
        qweight = torch.round(weight / scale.unsqueeze(1)).clamp(-127, 127).to(torch.int8)
        if backend == "int8_gemm":
            padded_out = (layer.out_features + 7) // 8 * 8
            padded_in = (layer.in_features + 7) // 8 * 8
            padded = torch.zeros(
                padded_out, padded_in, dtype=torch.int8, device=layer.weight.device
            )
            padded[: layer.out_features, : layer.in_features] = qweight
            qweight = padded
        return cls(
            layer.in_features,
            layer.out_features,
            qweight.to(layer.weight.device),
            scale.to(layer.weight.device),
            cast(Optional[Tensor], layer.bias),
            backend=backend,
        )

    def dequantized_weight(self, dtype: torch.dtype) -> Tensor:
        """Materialize the floating-point weight used by the reference path."""
        qweight = cast(Tensor, getattr(self, "qweight"))
        scale = cast(Tensor, getattr(self, "scale"))
        return qweight[: self.out_features, : self.in_features].to(dtype=dtype) * scale.to(
            dtype=dtype
        ).unsqueeze(1)

    def _int8_gemm_forward(self, input: Tensor) -> Optional[Tensor]:  # pragma: no cover
        """Run CUDA int8 GEMM, returning None when the backend is unavailable."""
        int_mm = getattr(torch, "_int_mm", None)
        if not input.is_cuda or int_mm is None or not input.is_floating_point():
            return None
        original_shape = input.shape[:-1]
        rows = input.numel() // input.shape[-1]
        if rows < _MIN_INT8_GEMM_ROWS:
            return None
        flattened = input.reshape(rows, input.shape[-1]).float()
        activation_scale = (
            torch.clamp(flattened.abs().amax(dim=1), min=torch.finfo(torch.float32).tiny) / 127.0
        )
        quantized_input = torch.round(flattened / activation_scale.unsqueeze(1)).clamp(-127, 127)
        quantized_input = quantized_input.to(torch.int8)
        padded_rows = max(rows, 17)
        if padded_rows != rows:
            row_padding = torch.zeros(
                padded_rows - rows,
                quantized_input.shape[1],
                dtype=torch.int8,
                device=input.device,
            )
            quantized_input = torch.cat((quantized_input, row_padding), dim=0)
            activation_scale = torch.cat(
                (activation_scale, torch.ones(padded_rows - rows, device=input.device)), dim=0
            )
        try:
            accumulated = int_mm(quantized_input, cast(Tensor, getattr(self, "qweight")).t())
        except RuntimeError:
            return None
        weight_scale = cast(Tensor, getattr(self, "scale"))[: self.out_features]
        output = accumulated[:, : self.out_features].float()
        output = output * activation_scale.unsqueeze(1) * weight_scale.unsqueeze(0)
        output = output[:rows].to(dtype=input.dtype).reshape(*original_shape, self.out_features)
        bias_value = cast(Optional[Tensor], self.bias)
        if bias_value is not None:
            output = output + bias_value.to(dtype=input.dtype)
        return output

    def _bitsandbytes_forward(self, input: Tensor) -> Optional[Tensor]:  # pragma: no cover
        """Run the optional bitsandbytes vectorwise int8 path."""
        if not input.is_cuda or not input.is_floating_point():
            return None
        try:
            import bitsandbytes.functional as bnb_functional  # type: ignore[import-not-found]
        except (ImportError, OSError):
            return None
        original_shape = input.shape[:-1]
        rows = input.numel() // input.shape[-1]
        flattened = input.reshape(rows, input.shape[-1]).to(torch.float16)
        try:
            quantized_input, row_stats, outliers = bnb_functional.int8_vectorwise_quant(flattened)
            if outliers is not None:
                return None
            quantized_weight = cast(Tensor, getattr(self, "qweight"))[
                : self.out_features, : self.in_features
            ]
            accumulated = bnb_functional.int8_linear_matmul(quantized_input, quantized_weight)
            weight_stats = cast(Tensor, getattr(self, "scale"))[: self.out_features] * 127.0
            bias_value = cast(Optional[Tensor], self.bias)
            bias = None if bias_value is None else bias_value.to(dtype=torch.float16)
            output = bnb_functional.int8_mm_dequant(accumulated, row_stats, weight_stats, bias=bias)
        except (RuntimeError, ValueError):
            return None
        return output.to(dtype=input.dtype).reshape(*original_shape, self.out_features)

    def set_backend(self, backend: str) -> None:
        """Switch execution backend, padding weights if fused GEMM is selected."""
        if backend not in {"reference", "int8_gemm", "bitsandbytes"}:
            raise ValueError("backend must be 'reference', 'int8_gemm', or 'bitsandbytes'")
        if backend == "int8_gemm":
            qweight = cast(Tensor, getattr(self, "qweight"))
            padded_out = (self.out_features + 7) // 8 * 8
            padded_in = (self.in_features + 7) // 8 * 8
            if qweight.shape != (padded_out, padded_in):
                padded = torch.zeros(padded_out, padded_in, dtype=torch.int8, device=qweight.device)
                padded[: self.out_features, : self.in_features] = qweight[
                    : self.out_features, : self.in_features
                ]
                self.register_buffer("qweight", padded)
        self.backend = backend

    def forward(self, input: Tensor) -> Tensor:
        """Apply the quantized linear transformation."""
        if self.backend == "int8_gemm":
            fused_output = self._int8_gemm_forward(input)
            if fused_output is not None:
                return fused_output
        if self.backend == "bitsandbytes":
            bnb_output = self._bitsandbytes_forward(input)
            if bnb_output is not None:
                return bnb_output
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
    resolved_config = config if config is not None else QuantizationConfig()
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
            if isinstance(child, nn.Linear) and not _matches(
                full_name, resolved_config.exclude_patterns
            ):
                if not child.weight.is_floating_point():
                    continue
                replacement = QuantizedLinear.from_linear(child, backend=resolved_config.backend)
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

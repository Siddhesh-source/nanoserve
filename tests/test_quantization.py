"""Tests for portable weight-only quantization."""

import pytest
import torch
from torch import nn
from typing import cast

from nanoserve.quantization import QuantizationConfig, QuantizedLinear, quantize_model


def test_quantized_linear_preserves_shape_and_is_close() -> None:
    torch.manual_seed(7)
    layer = nn.Linear(12, 5)
    quantized = QuantizedLinear.from_linear(layer)
    inputs = torch.randn(4, 12)

    expected = layer(inputs)
    actual = quantized(inputs)

    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert torch.allclose(actual, expected, atol=0.02, rtol=0.02)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA int8 GEMM is required")
def test_int8_gemm_matches_reference_on_cuda() -> None:
    torch.manual_seed(11)
    layer = nn.Linear(64, 48, device="cuda", dtype=torch.float16)
    reference = QuantizedLinear.from_linear(layer, backend="reference")
    fused = QuantizedLinear.from_linear(layer, backend="int8_gemm")
    inputs = torch.randn(32, 64, device="cuda", dtype=torch.float16)

    expected = reference(inputs)
    actual = fused(inputs)

    assert actual.shape == expected.shape
    assert torch.allclose(actual, expected, atol=0.12, rtol=0.12)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA bitsandbytes is required")
def test_bitsandbytes_matches_reference_on_cuda() -> None:
    pytest.importorskip("bitsandbytes")
    torch.manual_seed(13)
    layer = nn.Linear(64, 48, device="cuda", dtype=torch.float16)
    reference = QuantizedLinear.from_linear(layer, backend="reference")
    bnb_layer = QuantizedLinear.from_linear(layer, backend="bitsandbytes")
    inputs = torch.randn(32, 64, device="cuda", dtype=torch.float16)

    expected = reference(inputs)
    actual = bnb_layer(inputs)

    assert actual.shape == expected.shape
    assert torch.allclose(actual, expected, atol=0.12, rtol=0.12)


def test_int8_gemm_falls_back_on_cpu() -> None:
    torch.manual_seed(12)
    layer = nn.Linear(12, 5)
    fused = QuantizedLinear.from_linear(layer, backend="int8_gemm")
    inputs = torch.randn(4, 12)

    assert torch.allclose(fused(inputs), QuantizedLinear.from_linear(layer)(inputs), atol=0.02)


def test_bitsandbytes_backend_falls_back_without_cuda_or_optional_package() -> None:
    """The optional backend keeps the portable result when acceleration is unavailable."""

    torch.manual_seed(14)
    layer = nn.Linear(12, 5)
    reference = QuantizedLinear.from_linear(layer, backend="reference")
    optional = QuantizedLinear.from_linear(layer, backend="bitsandbytes")
    inputs = torch.randn(4, 12)

    assert torch.allclose(optional(inputs), reference(inputs), atol=0.02, rtol=0.02)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA int8 GEMM is required")
def test_set_backend_pads_reference_weights_for_cuda() -> None:
    layer = nn.Linear(63, 47, device="cuda", dtype=torch.float16)
    quantized = QuantizedLinear.from_linear(layer)
    quantized.set_backend("int8_gemm")

    assert quantized.backend == "int8_gemm"
    assert quantized.qweight.shape == (48, 64)
    assert quantized(torch.randn(32, 63, device="cuda", dtype=torch.float16)).shape == (32, 47)


def test_quantized_linear_handles_zero_channel() -> None:
    layer = nn.Linear(3, 2, bias=False)
    with torch.no_grad():
        layer.weight.zero_()

    quantized = QuantizedLinear.from_linear(layer)
    assert torch.equal(quantized(torch.ones(1, 3)), torch.zeros(1, 2))


def test_quantize_model_replaces_nested_linears_and_reports_memory() -> None:
    model = nn.Sequential(nn.Linear(8, 6), nn.Sequential(nn.Linear(6, 4)))

    stats = quantize_model(model)

    assert stats.layers_quantized == 2
    assert stats.bytes_saved > 0
    assert stats.compression_ratio > 2.0
    assert isinstance(model[0], QuantizedLinear)
    assert isinstance(model[1][0], QuantizedLinear)


def test_quantize_model_respects_exclusions() -> None:
    model = nn.Sequential(nn.Linear(8, 6), nn.Linear(6, 4))

    stats = quantize_model(model, QuantizationConfig(exclude_patterns=("0",)))

    assert stats.layers_quantized == 1
    assert isinstance(model[0], nn.Linear)
    assert isinstance(model[1], QuantizedLinear)


def test_quantize_model_preserves_common_output_head_by_default() -> None:
    model = nn.Module()
    model.body = nn.Linear(8, 6)
    model.lm_head = nn.Linear(6, 4)

    stats = quantize_model(model)

    assert stats.layers_quantized == 1
    assert isinstance(model.body, QuantizedLinear)
    assert isinstance(model.lm_head, nn.Linear)


def test_quantize_model_can_be_called_twice_without_requantizing() -> None:
    model = nn.Sequential(nn.Linear(4, 3))
    first = quantize_model(model)
    second = quantize_model(model)

    assert first.layers_quantized == 1
    assert second.layers_quantized == 0
    assert isinstance(model[0], QuantizedLinear)


def test_quantize_model_rejects_bare_linear_root() -> None:
    with pytest.raises(ValueError, match="root cannot be replaced"):
        quantize_model(nn.Linear(4, 3))


def test_quantization_rejects_unsupported_width() -> None:
    with pytest.raises(ValueError, match="bits=8"):
        QuantizationConfig(bits=4)
    with pytest.raises(ValueError, match="backend"):
        QuantizationConfig(backend="unknown")


@pytest.mark.parametrize(
    "qweight, scale, message",
    [
        (torch.zeros(2, 3, dtype=torch.float32), torch.ones(2), "qweight"),
        (torch.zeros(2, 3, dtype=torch.int8), torch.ones(3), "scale"),
    ],
)
def test_quantized_linear_rejects_invalid_serialized_tensors(
    qweight: torch.Tensor, scale: torch.Tensor, message: str
) -> None:
    """Corrupt serialized quantization state fails before registration."""

    with pytest.raises(ValueError, match=message):
        QuantizedLinear(3, 2, qweight, scale, None)


def test_quantized_linear_rejects_invalid_backend_switch() -> None:
    """Runtime backend changes accept only registered implementations."""

    quantized = QuantizedLinear.from_linear(nn.Linear(3, 2))
    with pytest.raises(ValueError, match="backend"):
        quantized.set_backend("missing")


def test_quantized_state_round_trip() -> None:
    torch.manual_seed(9)
    source = QuantizedLinear.from_linear(nn.Linear(5, 3))
    restored = QuantizedLinear(
        5,
        3,
        torch.zeros_like(cast(torch.Tensor, source.qweight)),
        torch.ones_like(cast(torch.Tensor, source.scale)),
        torch.zeros_like(cast(torch.Tensor, source.bias)),
    )
    restored.load_state_dict(source.state_dict())

    inputs = torch.randn(2, 5)
    assert torch.equal(cast(torch.Tensor, source.qweight), cast(torch.Tensor, restored.qweight))
    assert torch.allclose(source(inputs), restored(inputs))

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

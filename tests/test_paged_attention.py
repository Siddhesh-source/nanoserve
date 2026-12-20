"""Correctness tests for the direct reference paged-attention path."""

import pytest
import torch

from nanoserve.paged_attention import paged_decode_attention


def test_paged_attention_matches_dense_gqa_reference() -> None:
    """Paged attention should match dense attention, including grouped KV heads."""

    query = torch.tensor(
        [
            [[[1.0, 0.0]], [[0.0, 1.0]], [[1.0, 1.0]], [[-1.0, 0.5]]],
            [[[0.5, 0.5]], [[-0.5, 1.0]], [[1.0, -1.0]], [[0.0, 1.0]]],
        ],
        dtype=torch.float32,
    )
    keys = torch.arange(2 * 2 * 3 * 2 * 2, dtype=torch.float32).reshape(2, 2, 3, 2, 2) / 10
    values = (keys + 10).clone()
    lengths = (5, 2)
    block_size = 3

    actual = paged_decode_attention(query, keys, values, lengths, block_size)

    expected_rows = []
    for row, length in enumerate(lengths):
        dense_keys = keys[row].reshape(-1, 2, 2)[:length]
        dense_values = values[row].reshape(-1, 2, 2)[:length]
        dense_keys = dense_keys.transpose(0, 1).repeat_interleave(2, 0)
        dense_values = dense_values.transpose(0, 1).repeat_interleave(2, 0)
        scores = torch.matmul(query[row : row + 1], dense_keys.unsqueeze(0).transpose(-1, -2))
        weights = torch.softmax(scores / 2**0.5, dim=-1)
        expected_rows.append(torch.matmul(weights, dense_values.unsqueeze(0))[0])
    expected = torch.stack(expected_rows)

    assert torch.allclose(actual, expected, rtol=1e-6, atol=1e-6)


def test_vectorized_sdpa_matches_reference_with_current_tokens() -> None:
    """The batched SDPA path must preserve masked, grouped-attention semantics."""

    torch.manual_seed(7)
    query = torch.randn((3, 4, 1, 8), dtype=torch.float32)
    keys = torch.randn((3, 3, 4, 2, 8), dtype=torch.float32)
    values = torch.randn_like(keys)
    current_keys = torch.randn((3, 2, 1, 8), dtype=torch.float32)
    current_values = torch.randn_like(current_keys)
    lengths = (0, 5, 9)

    reference = paged_decode_attention(
        query,
        keys,
        values,
        lengths,
        4,
        current_keys=current_keys,
        current_values=current_values,
    )
    vectorized = paged_decode_attention(
        query,
        keys,
        values,
        lengths,
        4,
        current_keys=current_keys,
        current_values=current_values,
        use_sdpa=True,
    )

    assert torch.allclose(vectorized, reference, rtol=1e-5, atol=1e-5)


def test_vectorized_sdpa_keeps_empty_rows_zero() -> None:
    """A row with no historical or current KV must not produce NaNs."""

    query = torch.ones((2, 2, 1, 4), dtype=torch.float32)
    blocks = torch.randn((2, 2, 2, 1, 4), dtype=torch.float32)

    actual = paged_decode_attention(query, blocks, blocks, (0, 3), 2, use_sdpa=True)

    assert torch.equal(actual[0], torch.zeros_like(actual[0]))


def test_triton_path_is_not_used_without_cuda() -> None:
    """The fused path must fail explicitly instead of silently changing paths."""

    if torch.cuda.is_available():
        pytest.skip("CPU-only guard is not applicable on CUDA hosts")
    query = torch.ones((1, 1, 1, 4), dtype=torch.float32)
    blocks = torch.ones((1, 1, 2, 1, 4), dtype=torch.float32)

    with pytest.raises((RuntimeError, ValueError), match="Triton|CUDA"):
        paged_decode_attention(query, blocks, blocks, (1,), 2, use_triton=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_triton_attention_matches_reference_with_mixed_lengths() -> None:
    """CUDA Triton attention must match the reference including current KV."""

    pytest.importorskip("triton")
    torch.manual_seed(11)
    query = torch.randn((3, 4, 1, 8), device="cuda", dtype=torch.float32)
    keys = torch.randn((3, 3, 4, 2, 8), device="cuda", dtype=torch.float32)
    values = torch.randn_like(keys)
    current_keys = torch.randn((3, 2, 1, 8), device="cuda", dtype=torch.float32)
    current_values = torch.randn_like(current_keys)
    lengths = (0, 5, 9)

    reference = paged_decode_attention(
        query,
        keys,
        values,
        lengths,
        4,
        current_keys=current_keys,
        current_values=current_values,
    )
    fused = paged_decode_attention(
        query,
        keys,
        values,
        lengths,
        4,
        current_keys=current_keys,
        current_values=current_values,
        use_triton=True,
    )

    assert torch.allclose(fused, reference, rtol=2e-3, atol=2e-3)


def test_paged_attention_rejects_incompatible_head_counts() -> None:
    """Invalid GQA dimensions should fail before producing misleading output."""

    query = torch.zeros((1, 3, 1, 2))
    blocks = torch.zeros((1, 1, 2, 2, 2))

    try:
        paged_decode_attention(query, blocks, blocks, (1,), 2)
    except ValueError as error:
        assert "divisible" in str(error)
    else:
        raise AssertionError("incompatible query/KV head counts were accepted")


def test_paged_attention_handles_empty_rows_and_custom_scale() -> None:
    """Empty logical sequences should be safe and a zero scale should be honored."""

    query = torch.ones((2, 2, 1, 4), dtype=torch.float32)
    blocks = torch.randn((2, 2, 2, 1, 4), dtype=torch.float32)

    actual = paged_decode_attention(query, blocks, blocks, (0, 3), 2, scale=0.0)

    assert torch.equal(actual[0], torch.zeros_like(actual[0]))
    assert torch.allclose(actual[1], blocks[1, :2].reshape(-1, 1, 4)[:3].mean(0))


@pytest.mark.parametrize(
    "query, blocks, lengths, block_size, message",
    [
        (torch.zeros((1, 2, 2, 4)), torch.zeros((1, 1, 2, 1, 4)), (1,), 2, "query"),
        (torch.zeros((1, 2, 1, 4)), torch.zeros((1, 1, 2, 1, 4)), (3,), 2, "exceeds"),
        (torch.zeros((1, 3, 1, 4)), torch.zeros((1, 1, 2, 2, 4)), (1,), 2, "divisible"),
    ],
)
def test_paged_attention_rejects_invalid_shapes(
    query: torch.Tensor,
    blocks: torch.Tensor,
    lengths: tuple[int, ...],
    block_size: int,
    message: str,
) -> None:
    """Malformed paged attention inputs should fail with actionable errors."""

    with pytest.raises(ValueError, match=message):
        paged_decode_attention(query, blocks, blocks, lengths, block_size)

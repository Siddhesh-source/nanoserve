"""Correctness tests for the direct reference paged-attention path."""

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

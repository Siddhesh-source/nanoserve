"""Reference attention over fixed-size paged key/value blocks."""

from typing import Optional, Tuple

import torch
import torch.nn.functional as F


def paged_decode_attention(
    query: torch.Tensor,
    key_blocks: torch.Tensor,
    value_blocks: torch.Tensor,
    sequence_lengths: Tuple[int, ...],
    block_size: int,
    scale: Optional[float] = None,
) -> torch.Tensor:
    """Compute one decode attention step directly from paged KV blocks.

    Args:
        query: Query tensor with shape ``(batch, query_heads, 1, head_dim)``.
        key_blocks: Paged keys with shape ``(batch, blocks, block_size,
            kv_heads, head_dim)``.
        value_blocks: Paged values with the same shape as ``key_blocks``.
        sequence_lengths: Number of valid historical tokens in each row.
        block_size: Number of token slots in every physical block.
        scale: Optional attention scale. If omitted, ``1 / sqrt(head_dim)``.

    Returns:
        Attention output with shape ``(batch, query_heads, 1, head_dim)``.

    This intentionally favors a transparent reference implementation over a
    fused kernel. It gathers only the blocks addressed by each row's block
    table and never creates a padded batch-wide compact KV tensor.
    """

    if query.ndim != 4 or query.shape[2] != 1:
        raise ValueError("query must have shape (batch, query_heads, 1, head_dim)")
    if key_blocks.shape != value_blocks.shape or key_blocks.ndim != 5:
        raise ValueError("key_blocks and value_blocks must have identical rank-5 shapes")
    if key_blocks.shape[0] != query.shape[0] or key_blocks.shape[2] != block_size:
        raise ValueError("paged KV dimensions do not match query or block_size")
    if len(sequence_lengths) != query.shape[0] or any(length < 0 for length in sequence_lengths):
        raise ValueError("sequence_lengths must contain one non-negative length per query")
    query_heads = query.shape[1]
    kv_heads = key_blocks.shape[3]
    if query_heads % kv_heads:
        raise ValueError("query head count must be divisible by KV head count")
    if key_blocks.shape[4] != query.shape[3]:
        raise ValueError("query and KV head dimensions must match")

    outputs = []
    resolved_scale = scale or query.shape[-1] ** -0.5
    groups = query_heads // kv_heads
    for row, length in enumerate(sequence_lengths):
        if length == 0:
            outputs.append(torch.zeros_like(query[row]))
            continue
        block_count = (length + block_size - 1) // block_size
        keys = key_blocks[row, :block_count].reshape(-1, kv_heads, query.shape[-1])[:length]
        values = value_blocks[row, :block_count].reshape(-1, kv_heads, query.shape[-1])[:length]
        keys = keys.transpose(0, 1).repeat_interleave(groups, dim=0).unsqueeze(0)
        values = values.transpose(0, 1).repeat_interleave(groups, dim=0).unsqueeze(0)
        scores = torch.matmul(query[row : row + 1], keys.transpose(-1, -2)) * resolved_scale
        weights = F.softmax(scores, dim=-1).to(dtype=values.dtype)
        outputs.append(torch.matmul(weights, values)[0])
    return torch.stack(outputs, dim=0)

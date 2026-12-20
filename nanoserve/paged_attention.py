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
    current_keys: Optional[torch.Tensor] = None,
    current_values: Optional[torch.Tensor] = None,
    use_sdpa: bool = False,
    use_triton: bool = False,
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
        current_keys: Optional current-token keys with shape ``(batch, kv_heads,
            1, head_dim)``.
        current_values: Optional current-token values with the same shape as
            ``current_keys``.
        use_triton: Use the optional CUDA Triton kernel when ``True``.

    Returns:
        Attention output with shape ``(batch, query_heads, 1, head_dim)``.

    This intentionally favors a transparent reference implementation over a
    fused kernel. It gathers only the blocks addressed by each row's block
    table and never creates a padded batch-wide compact KV tensor.
    """

    if query.ndim != 4 or query.shape[2] != 1:
        raise ValueError("query must have shape (batch, query_heads, 1, head_dim)")
    if not isinstance(block_size, int) or block_size <= 0:
        raise ValueError("block_size must be a positive integer")
    if key_blocks.shape != value_blocks.shape or key_blocks.ndim != 5:
        raise ValueError("key_blocks and value_blocks must have identical rank-5 shapes")
    if key_blocks.shape[0] != query.shape[0] or key_blocks.shape[2] != block_size:
        raise ValueError("paged KV dimensions do not match query or block_size")
    if len(sequence_lengths) != query.shape[0] or any(length < 0 for length in sequence_lengths):
        raise ValueError("sequence_lengths must contain one non-negative length per query")
    if any(length > key_blocks.shape[1] * block_size for length in sequence_lengths):
        raise ValueError("sequence length exceeds the supplied paged blocks")
    query_heads = query.shape[1]
    kv_heads = key_blocks.shape[3]
    if query_heads % kv_heads:
        raise ValueError("query head count must be divisible by KV head count")
    if key_blocks.shape[4] != query.shape[3]:
        raise ValueError("query and KV head dimensions must match")
    if current_keys is not None:
        if current_values is None or (
            current_keys.shape != current_values.shape
            or current_keys.ndim != 4
            or current_keys.shape[0] != query.shape[0]
            or current_keys.shape[1] != kv_heads
            or current_keys.shape[2] != 1
            or current_keys.shape[3] != query.shape[3]
        ):
            raise ValueError("current KV tensors must have shape (batch, kv_heads, 1, head_dim)")
    elif current_values is not None:
        raise ValueError("current_keys and current_values must be provided together")

    if use_triton:
        from .triton_attention import triton_decode_attention

        return triton_decode_attention(
            query,
            key_blocks,
            value_blocks,
            sequence_lengths,
            block_size,
            scale,
            current_keys,
            current_values,
        )

    outputs = []
    resolved_scale = query.shape[-1] ** -0.5 if scale is None else scale
    groups = query_heads // kv_heads
    if use_sdpa:
        # The physical blocks for each row are already contiguous in the
        # caller's block table. Flattening that view once avoids the previous
        # per-row Python copies and leaves only the final partial block under
        # the validity mask.
        keys = key_blocks.reshape(query.shape[0], -1, kv_heads, query.shape[-1])
        values = value_blocks.reshape(query.shape[0], -1, kv_heads, query.shape[-1])
        lengths = torch.as_tensor(sequence_lengths, device=query.device, dtype=torch.long)
        if current_keys is not None:
            assert current_values is not None
            # Current K/V belongs immediately after each row's logical
            # history. A scatter keeps that position correct even when rows
            # have different lengths, without returning to a Python loop.
            current_position = lengths
            keys = torch.cat((keys, torch.zeros_like(keys[:, :1])), dim=1)
            values = torch.cat((values, torch.zeros_like(values[:, :1])), dim=1)
            current_index = current_position[:, None, None, None].expand(
                -1, 1, kv_heads, query.shape[-1]
            )
            keys = keys.scatter(1, current_index, current_keys.transpose(1, 2))
            values = values.scatter(1, current_index, current_values.transpose(1, 2))
            lengths = current_position + 1
        valid = torch.arange(keys.shape[1], device=query.device).unsqueeze(0) < lengths.unsqueeze(1)
        keys = keys.transpose(1, 2).repeat_interleave(groups, dim=1)
        values = values.transpose(1, 2).repeat_interleave(groups, dim=1)
        output = F.scaled_dot_product_attention(
            query,
            keys,
            values,
            attn_mask=valid[:, None, None, :],
            dropout_p=0.0,
            scale=resolved_scale,
        )
        return output.masked_fill((lengths == 0)[:, None, None, None], 0.0)
    for row, length in enumerate(sequence_lengths):
        if length == 0 and current_keys is None:
            outputs.append(torch.zeros_like(query[row]))
            continue
        block_count = (length + block_size - 1) // block_size
        keys = key_blocks[row, :block_count].reshape(-1, kv_heads, query.shape[-1])[:length]
        values = value_blocks[row, :block_count].reshape(-1, kv_heads, query.shape[-1])[:length]
        if current_keys is not None:
            assert current_values is not None
            keys = torch.cat((keys, current_keys[row].permute(1, 0, 2)), dim=0)
            values = torch.cat((values, current_values[row].permute(1, 0, 2)), dim=0)
        keys = keys.transpose(0, 1).repeat_interleave(groups, dim=0).unsqueeze(0)
        values = values.transpose(0, 1).repeat_interleave(groups, dim=0).unsqueeze(0)
        scores = torch.matmul(query[row : row + 1], keys.transpose(-1, -2)) * resolved_scale
        weights = F.softmax(scores, dim=-1).to(dtype=values.dtype)
        outputs.append(torch.matmul(weights, values)[0])
    return torch.stack(outputs, dim=0)

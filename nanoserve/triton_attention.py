"""Optional Triton fused kernel for one-step paged decode attention."""

from typing import Optional, Tuple

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - exercised by the CPU-only environment
    triton = None
    tl = None


if triton is not None:

    @triton.jit
    def _paged_decode_kernel(
        query_ptr,
        key_ptr,
        value_ptr,
        current_key_ptr,
        current_value_ptr,
        sequence_lengths_ptr,
        output_ptr,
        query_stride_batch,
        query_stride_head,
        key_stride_batch,
        key_stride_block,
        key_stride_slot,
        key_stride_head,
        key_stride_dim,
        current_stride_batch,
        current_stride_head,
        current_stride_dim,
        output_stride_batch,
        output_stride_head,
        query_heads: tl.constexpr,
        kv_heads: tl.constexpr,
        num_blocks: tl.constexpr,
        block_size: tl.constexpr,
        head_dim: tl.constexpr,
        scale,
        has_current: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Compute one query-head output using online softmax over paged KV."""

        program_id = tl.program_id(0)
        batch = program_id // query_heads
        query_head = program_id % query_heads
        kv_head = query_head // (query_heads // kv_heads)
        history_length = tl.load(sequence_lengths_ptr + batch)
        total_length = history_length + (1 if has_current else 0)
        dimensions = tl.arange(0, BLOCK_D)
        dimension_mask = dimensions < head_dim
        query_offset = batch * query_stride_batch + query_head * query_stride_head + dimensions
        query_value = tl.load(query_ptr + query_offset, mask=dimension_mask, other=0.0)

        max_value = tl.full((), float("-inf"), tl.float32)
        normalizer = tl.zeros((), dtype=tl.float32)
        accumulator = tl.zeros((BLOCK_D,), dtype=tl.float32)
        max_tokens = num_blocks * block_size + 1
        for start in range(0, max_tokens, BLOCK_N):
            positions = start + tl.arange(0, BLOCK_N)
            valid = positions < total_length
            historical = positions < history_length
            block_index = positions // block_size
            slot = positions % block_size
            key_offset = (
                batch * key_stride_batch
                + block_index[:, None] * key_stride_block
                + slot[:, None] * key_stride_slot
                + kv_head * key_stride_head
                + dimensions[None, :] * key_stride_dim
            )
            key_value = tl.load(
                key_ptr + key_offset,
                mask=historical[:, None] & dimension_mask[None, :],
                other=0.0,
            )
            value_value = tl.load(
                value_ptr + key_offset,
                mask=historical[:, None] & dimension_mask[None, :],
                other=0.0,
            )
            if has_current:
                current = positions == history_length
                current_offset = (
                    batch * current_stride_batch
                    + kv_head * current_stride_head
                    + dimensions * current_stride_dim
                )
                current_key = tl.load(
                    current_key_ptr + current_offset, mask=dimension_mask, other=0.0
                )
                current_value = tl.load(
                    current_value_ptr + current_offset, mask=dimension_mask, other=0.0
                )
                key_value = tl.where(current[:, None], current_key[None, :], key_value)
                value_value = tl.where(current[:, None], current_value[None, :], value_value)

            scores = tl.sum(query_value[None, :] * key_value, axis=1) * scale
            scores = tl.where(valid, scores, float("-inf"))
            block_max = tl.max(scores, axis=0)
            new_max = tl.maximum(max_value, block_max)
            probabilities = tl.exp(scores - new_max)
            old_scale = tl.exp(max_value - new_max)
            normalizer = normalizer * old_scale + tl.sum(probabilities, axis=0)
            accumulator = accumulator * old_scale + tl.sum(
                probabilities[:, None] * value_value, axis=0
            )
            max_value = new_max

        output_offset = batch * output_stride_batch + query_head * output_stride_head + dimensions
        output_value = accumulator / normalizer
        tl.store(output_ptr + output_offset, output_value, mask=dimension_mask)


def triton_decode_attention(
    query: torch.Tensor,
    key_blocks: torch.Tensor,
    value_blocks: torch.Tensor,
    sequence_lengths: Tuple[int, ...],
    block_size: int,
    scale: Optional[float] = None,
    current_keys: Optional[torch.Tensor] = None,
    current_values: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Run fused paged decode attention on CUDA tensors using Triton."""

    if triton is None:
        raise RuntimeError("Triton is not installed")
    if not query.is_cuda:
        raise ValueError("Triton paged attention requires CUDA tensors")
    if key_blocks.shape != value_blocks.shape or key_blocks.ndim != 5:
        raise ValueError("key_blocks and value_blocks must have identical rank-5 shapes")
    if query.ndim != 4 or query.shape[2] != 1:
        raise ValueError("query must have shape (batch, query_heads, 1, head_dim)")
    batch, query_heads, _, head_dim = query.shape
    _, num_blocks, resolved_block_size, kv_heads, resolved_head_dim = key_blocks.shape
    if resolved_block_size != block_size or resolved_head_dim != head_dim:
        raise ValueError("paged KV dimensions do not match query or block_size")
    if len(sequence_lengths) != batch or any(length < 0 for length in sequence_lengths):
        raise ValueError("sequence_lengths must contain one non-negative length per query")
    if any(length > num_blocks * block_size for length in sequence_lengths):
        raise ValueError("sequence length exceeds the supplied paged blocks")
    if query_heads % kv_heads:
        raise ValueError("query head count must be divisible by KV head count")
    if current_keys is not None:
        if current_values is None or current_keys.shape != current_values.shape:
            raise ValueError("current_keys and current_values must have identical shapes")
        if current_keys.shape != (batch, kv_heads, 1, head_dim):
            raise ValueError("current KV tensors must have shape (batch, kv_heads, 1, head_dim)")
        current_keys_flat = current_keys[:, :, 0, :].contiguous()
        current_values_flat = current_values[:, :, 0, :].contiguous()
        has_current = True
    elif current_values is not None:
        raise ValueError("current_keys and current_values must be provided together")
    else:
        current_keys_flat = torch.empty(
            (batch, kv_heads, head_dim), device=query.device, dtype=query.dtype
        )
        current_values_flat = torch.empty_like(current_keys_flat)
        has_current = False

    output = torch.empty_like(query)
    resolved_scale = head_dim**-0.5 if scale is None else scale
    block = triton.next_power_of_2(head_dim)
    _paged_decode_kernel[(batch * query_heads,)](
        query,
        key_blocks,
        value_blocks,
        current_keys_flat,
        current_values_flat,
        torch.tensor(sequence_lengths, device=query.device, dtype=torch.int32),
        output,
        query.stride(0),
        query.stride(1),
        key_blocks.stride(0),
        key_blocks.stride(1),
        key_blocks.stride(2),
        key_blocks.stride(3),
        key_blocks.stride(4),
        current_keys_flat.stride(0),
        current_keys_flat.stride(1),
        current_keys_flat.stride(2),
        output.stride(0),
        output.stride(1),
        query_heads=query_heads,
        kv_heads=kv_heads,
        num_blocks=num_blocks,
        block_size=block_size,
        head_dim=head_dim,
        scale=resolved_scale,
        has_current=has_current,
        BLOCK_D=block,
        BLOCK_N=64,
        num_warps=4,
    )
    return output

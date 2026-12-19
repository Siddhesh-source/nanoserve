"""Paged key/value cache storage for autoregressive inference."""

from dataclasses import dataclass
from math import ceil
from typing import Dict, List, Tuple, Union

import torch


class CacheCapacityError(RuntimeError):
    """Raised when a cache cannot reserve enough blocks."""


@dataclass(frozen=True)
class KVCacheConfig:
    """Static dimensions and placement for a paged KV cache."""

    num_blocks: int
    block_size: int
    num_layers: int
    num_kv_heads: int
    head_dim: int
    dtype: torch.dtype = torch.float16
    device: Union[str, torch.device] = "cpu"


@dataclass
class _SequenceState:
    """Mutable allocation state for one logical sequence."""

    block_table: List[int]
    num_tokens: int = 0
    reserved_tokens: int = 0


class PagedKVCache:
    """Store sequence KV tensors in fixed-size blocks."""

    def __init__(self, config: KVCacheConfig) -> None:
        self.config = config
        self._validate_config()
        shape = (
            config.num_layers,
            config.num_blocks,
            config.block_size,
            config.num_kv_heads,
            config.head_dim,
        )
        self._keys = torch.empty(shape, dtype=config.dtype, device=config.device)
        self._values = torch.empty_like(self._keys)
        self._free_blocks = list(range(config.num_blocks - 1, -1, -1))
        self._sequences: Dict[str, _SequenceState] = {}

    @property
    def capacity_tokens(self) -> int:
        """Return total token capacity, including block padding."""

        return self.config.num_blocks * self.config.block_size

    @property
    def memory_bytes(self) -> int:
        """Return bytes reserved by key and value storage tensors."""

        return self._keys.numel() * self._keys.element_size() * 2

    @property
    def allocated_blocks(self) -> int:
        """Return the number of blocks assigned to sequences."""

        return self.config.num_blocks - len(self._free_blocks)

    @property
    def free_blocks(self) -> int:
        """Return the number of blocks available for allocation."""

        return len(self._free_blocks)

    def allocate_sequence(
        self,
        sequence_id: str,
        num_tokens: int = 0,
        reserved_tokens: int | None = None,
    ) -> Tuple[int, ...]:
        """Create a sequence and reserve logical capacity for future growth."""

        capacity = num_tokens if reserved_tokens is None else reserved_tokens
        self._validate_new_sequence(sequence_id, num_tokens, capacity)
        blocks = self._reserve_blocks(self._blocks_needed(capacity))
        self._sequences[sequence_id] = _SequenceState(
            list(blocks), num_tokens, capacity
        )
        return blocks

    def append_tokens(self, sequence_id: str, num_tokens: int) -> Tuple[int, ...]:
        """Grow a sequence and return newly added physical blocks."""

        state = self._get_state(sequence_id)
        if not isinstance(num_tokens, int) or num_tokens < 0:
            raise ValueError("num_tokens must be a non-negative integer")
        if num_tokens == 0:
            return ()

        old_blocks = len(state.block_table)
        new_total = state.num_tokens + num_tokens
        blocks_to_add = self._blocks_needed(new_total) - old_blocks
        new_blocks = self._reserve_blocks(blocks_to_add)
        state.block_table.extend(new_blocks)
        state.num_tokens = new_total
        state.reserved_tokens = max(state.reserved_tokens, new_total)
        return new_blocks

    def release_sequence(self, sequence_id: str) -> None:
        """Release all blocks assigned to a sequence."""

        state = self._sequences.pop(sequence_id, None)
        if state is None:
            raise KeyError(f"Unknown sequence: {sequence_id}")
        self._free_blocks.extend(state.block_table)
        self._free_blocks.sort(reverse=True)

    def get_block_table(self, sequence_id: str) -> Tuple[int, ...]:
        """Return physical block IDs in logical token order."""

        return tuple(self._get_state(sequence_id).block_table)

    def get_num_tokens(self, sequence_id: str) -> int:
        """Return the number of logical tokens in a sequence."""

        return self._get_state(sequence_id).num_tokens

    def can_append(self, sequence_id: str, num_tokens: int = 1) -> bool:
        """Return whether a sequence can grow without exceeding free blocks."""

        state = self._get_state(sequence_id)
        if not isinstance(num_tokens, int) or num_tokens < 0:
            raise ValueError("num_tokens must be a non-negative integer")
        additional_blocks = self._blocks_needed(state.num_tokens + num_tokens) - len(
            state.block_table
        )
        return additional_blocks <= len(self._free_blocks)

    def write(
        self,
        sequence_id: str,
        layer_idx: int,
        start_position: int,
        keys: torch.Tensor,
        values: torch.Tensor,
    ) -> None:
        """Write KV tensors with shape ``(tokens, kv_heads, head_dim)``."""

        state = self._get_state(sequence_id)
        self._validate_layer(layer_idx)
        if not isinstance(start_position, int) or start_position < 0:
            raise ValueError("start_position must be a non-negative integer")
        if keys.shape != values.shape:
            raise ValueError("keys and values must have identical shapes")
        expected_tail = (self.config.num_kv_heads, self.config.head_dim)
        if keys.ndim != 3 or tuple(keys.shape[1:]) != expected_tail:
            raise ValueError(
                "KV tensors must have shape (tokens, num_kv_heads, head_dim)"
            )
        end_position = start_position + keys.shape[0]
        if end_position > state.num_tokens:
            raise ValueError("write range exceeds the sequence token count")

        for offset in range(keys.shape[0]):
            position = start_position + offset
            block_index, slot = divmod(position, self.config.block_size)
            physical_block = state.block_table[block_index]
            self._keys[layer_idx, physical_block, slot].copy_(keys[offset])
            self._values[layer_idx, physical_block, slot].copy_(values[offset])

    def read(
        self, sequence_id: str, layer_idx: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Read a layer's KV tensors in logical token order."""

        state = self._get_state(sequence_id)
        self._validate_layer(layer_idx)
        shape = (state.num_tokens, self.config.num_kv_heads, self.config.head_dim)
        keys = torch.empty(shape, dtype=self.config.dtype, device=self.config.device)
        values = torch.empty_like(keys)
        for position in range(state.num_tokens):
            block_index, slot = divmod(position, self.config.block_size)
            physical_block = state.block_table[block_index]
            keys[position].copy_(self._keys[layer_idx, physical_block, slot])
            values[position].copy_(self._values[layer_idx, physical_block, slot])
        return keys, values

    def _blocks_needed(self, num_tokens: int) -> int:
        if not isinstance(num_tokens, int) or num_tokens < 0:
            raise ValueError("num_tokens must be a non-negative integer")
        return ceil(num_tokens / self.config.block_size)

    def _reserve_blocks(self, count: int) -> Tuple[int, ...]:
        if count > len(self._free_blocks):
            raise CacheCapacityError(
                f"Requested {count} blocks, but only {len(self._free_blocks)} remain"
            )
        blocks = tuple(self._free_blocks[-count:]) if count else ()
        if count:
            del self._free_blocks[-count:]
        return blocks

    def _get_state(self, sequence_id: str) -> _SequenceState:
        if sequence_id not in self._sequences:
            raise KeyError(f"Unknown sequence: {sequence_id}")
        return self._sequences[sequence_id]

    def _validate_config(self) -> None:
        fields = (
            self.config.num_blocks,
            self.config.block_size,
            self.config.num_layers,
            self.config.num_kv_heads,
            self.config.head_dim,
        )
        if any(not isinstance(value, int) or value <= 0 for value in fields):
            raise ValueError("All cache dimensions must be positive integers")

    def _validate_new_sequence(
        self, sequence_id: str, num_tokens: int, reserved_tokens: int
    ) -> None:
        if not isinstance(sequence_id, str) or not sequence_id:
            raise ValueError("sequence_id must be a non-empty string")
        if sequence_id in self._sequences:
            raise ValueError(f"Sequence already exists: {sequence_id}")
        self._blocks_needed(num_tokens)
        if not isinstance(reserved_tokens, int) or reserved_tokens < num_tokens:
            raise ValueError("reserved_tokens must be an integer >= num_tokens")
        self._blocks_needed(reserved_tokens)

    def _validate_layer(self, layer_idx: int) -> None:
        if (
            not isinstance(layer_idx, int)
            or not 0 <= layer_idx < self.config.num_layers
        ):
            raise IndexError(
                f"layer_idx must be between 0 and {self.config.num_layers - 1}"
            )

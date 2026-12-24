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
    namespace: str = "default"


@dataclass
class _PrefixEntry:
    """Reusable complete-block prefix owned by the prefix index."""

    tokens: Tuple[int, ...]
    block_table: Tuple[int, ...]
    last_access: int = 0
    hits: int = 0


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
        self._block_refcounts = [0] * config.num_blocks
        self._sequences: Dict[str, _SequenceState] = {}
        self._prefix_entries: Dict[Tuple[str, Tuple[int, ...]], _PrefixEntry] = {}
        self._prefix_clock = 0
        self._prefix_lookups = 0
        self._prefix_hits = 0
        self._prefix_hit_tokens = 0
        self._prefix_evictions = 0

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
    def logical_tokens(self) -> int:
        """Return the number of token positions currently materialized."""

        return sum(state.num_tokens for state in self._sequences.values())

    @property
    def reserved_tokens(self) -> int:
        """Return the logical capacity reserved by live sequences."""

        return sum(state.reserved_tokens for state in self._sequences.values())

    @property
    def padding_tokens(self) -> int:
        """Return physical block capacity not occupied by materialized tokens."""

        return self.allocated_blocks * self.config.block_size - self.logical_tokens

    @property
    def free_blocks(self) -> int:
        """Return the number of blocks available for allocation."""

        return len(self._free_blocks)

    @property
    def prefix_entries(self) -> int:
        """Return the number of reusable prefixes in the index."""

        return len(self._prefix_entries)

    @property
    def prefix_blocks(self) -> int:
        """Return the number of physical blocks held by prefix entries."""

        return len(
            {block for entry in self._prefix_entries.values() for block in entry.block_table}
        )

    @property
    def prefix_lookups(self) -> int:
        """Return the number of prefix-match requests."""

        return self._prefix_lookups

    @property
    def prefix_hits(self) -> int:
        """Return the number of requests that reused at least one prefix block."""

        return self._prefix_hits

    @property
    def prefix_misses(self) -> int:
        """Return the number of prefix-match requests with no reusable prefix."""

        return self._prefix_lookups - self._prefix_hits

    @property
    def prefix_hit_tokens(self) -> int:
        """Return the cumulative number of prompt tokens reused by matches."""

        return self._prefix_hit_tokens

    @property
    def prefix_evictions(self) -> int:
        """Return the number of reusable prefix entries evicted under pressure."""

        return self._prefix_evictions

    @property
    def prefix_hit_rate(self) -> float:
        """Return the fraction of prefix lookups that found a reusable prefix."""

        return self._prefix_hits / self._prefix_lookups if self._prefix_lookups else 0.0

    def allocate_sequence(
        self,
        sequence_id: str,
        num_tokens: int = 0,
        reserved_tokens: int | None = None,
        prefix_tokens: Tuple[int, ...] | None = None,
        namespace: str = "default",
    ) -> Tuple[int, ...]:
        """Create a namespaced sequence and reserve logical capacity for growth."""

        capacity = num_tokens if reserved_tokens is None else reserved_tokens
        namespace = self._validate_namespace(namespace)
        self._validate_new_sequence(sequence_id, num_tokens, capacity)
        matched_tokens = num_tokens
        shared_blocks: Tuple[int, ...] = ()
        if prefix_tokens:
            matched_tokens, shared_blocks = self._longest_prefix(prefix_tokens, namespace)
            if matched_tokens > num_tokens:
                raise ValueError("prefix match cannot exceed num_tokens")
        total_blocks = self._blocks_needed(capacity)
        if len(shared_blocks) > total_blocks:
            raise ValueError("prefix match exceeds reserved sequence capacity")
        protected_prefix = (
            namespace,
            tuple(prefix_tokens[:matched_tokens]) if prefix_tokens else (),
        )
        new_blocks = self._reserve_blocks(
            total_blocks - len(shared_blocks), protected_prefix=protected_prefix
        )
        for block in shared_blocks:
            self._block_refcounts[block] += 1
        blocks = shared_blocks + new_blocks
        self._sequences[sequence_id] = _SequenceState(
            list(blocks), matched_tokens, capacity, namespace
        )
        return blocks

    def match_prefix(self, tokens: Tuple[int, ...], namespace: str = "default") -> int:
        """Return the longest complete-block cached prefix length."""

        namespace = self._validate_namespace(namespace)
        self._prefix_lookups += 1
        matched_tokens, _ = self._longest_prefix(tokens, namespace, hit=True)
        if matched_tokens:
            self._prefix_hits += 1
            self._prefix_hit_tokens += matched_tokens
        return matched_tokens

    def register_prefix(
        self, sequence_id: str, tokens: Tuple[int, ...], namespace: str = "default"
    ) -> int:
        """Index complete prompt blocks from a live sequence for later reuse."""

        namespace = self._validate_namespace(namespace)
        state = self._get_state(sequence_id)
        if state.namespace != namespace:
            raise ValueError("namespace does not match the allocated sequence")
        complete_tokens = len(tokens) - len(tokens) % self.config.block_size
        if complete_tokens == 0 or complete_tokens > state.num_tokens:
            return 0
        for end in range(self.config.block_size, complete_tokens + 1, self.config.block_size):
            prefix = tuple(tokens[:end])
            block_count = self._blocks_needed(end)
            key = (namespace, prefix)
            entry = self._prefix_entries.get(key)
            if entry is not None:
                self._touch_prefix(entry)
                continue
            block_table = tuple(state.block_table[:block_count])
            for block in block_table:
                self._block_refcounts[block] += 1
            self._prefix_entries[key] = _PrefixEntry(prefix, block_table)
        return complete_tokens

    def clear_prefix_cache(self) -> None:
        """Release all prefix-index ownership while keeping live sequences safe."""

        entries = tuple(self._prefix_entries.values())
        self._prefix_entries.clear()
        for entry in entries:
            for block in entry.block_table:
                self._release_block(block)

    def append_tokens(self, sequence_id: str, num_tokens: int) -> Tuple[int, ...]:
        """Grow a sequence and return newly added physical blocks."""

        state = self._get_state(sequence_id)
        if not isinstance(num_tokens, int) or num_tokens < 0:
            raise ValueError("num_tokens must be a non-negative integer")
        if num_tokens == 0:
            return ()

        old_blocks = len(state.block_table)
        new_total = state.num_tokens + num_tokens
        blocks_to_add = max(0, self._blocks_needed(new_total) - old_blocks)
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
        for block in state.block_table:
            self._release_block(block)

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
            raise ValueError("KV tensors must have shape (tokens, num_kv_heads, head_dim)")
        end_position = start_position + keys.shape[0]
        if end_position > state.num_tokens:
            raise ValueError("write range exceeds the sequence token count")

        for offset in range(keys.shape[0]):
            position = start_position + offset
            block_index, slot = divmod(position, self.config.block_size)
            physical_block = self._ensure_writable_block(state, block_index)
            self._keys[layer_idx, physical_block, slot].copy_(keys[offset])
            self._values[layer_idx, physical_block, slot].copy_(values[offset])

    def write_batch(
        self,
        sequence_ids: Tuple[str, ...],
        layer_idx: int,
        start_positions: Tuple[int, ...],
        keys: torch.Tensor,
        values: torch.Tensor,
    ) -> None:
        """Write one equal-length KV span for several sequences in one dispatch.

        ``keys`` and ``values`` have shape ``(batch, tokens, kv_heads, head_dim)``.
        Sequence ownership and copy-on-write are validated before the indexed
        device write, so shared prefix blocks remain isolated.
        """

        self._validate_layer(layer_idx)
        if len(sequence_ids) != len(start_positions):
            raise ValueError("sequence_ids and start_positions must have equal length")
        if keys.shape != values.shape or keys.ndim != 4:
            raise ValueError(
                "batched KV tensors must have shape (batch, tokens, kv_heads, head_dim)"
            )
        expected_tail = (self.config.num_kv_heads, self.config.head_dim)
        if tuple(keys.shape[2:]) != expected_tail or keys.shape[0] != len(sequence_ids):
            raise ValueError("batched KV tensors do not match the cache configuration")
        token_count = keys.shape[1]
        if token_count == 0:
            return

        physical_blocks = []
        slots = []
        for sequence_id, start_position in zip(sequence_ids, start_positions):
            state = self._get_state(sequence_id)
            if not isinstance(start_position, int) or start_position < 0:
                raise ValueError("start positions must be non-negative integers")
            if start_position + token_count > state.num_tokens:
                raise ValueError("batched write range exceeds a sequence token count")
            for offset in range(token_count):
                block_index, slot = divmod(start_position + offset, self.config.block_size)
                physical_blocks.append(self._ensure_writable_block(state, block_index))
                slots.append(slot)

        block_indices = torch.tensor(physical_blocks, dtype=torch.long, device=self.config.device)
        slot_indices = torch.tensor(slots, dtype=torch.long, device=self.config.device)
        flat_keys = keys.reshape(-1, self.config.num_kv_heads, self.config.head_dim)
        flat_values = values.reshape(-1, self.config.num_kv_heads, self.config.head_dim)
        self._keys[layer_idx].index_put_((block_indices, slot_indices), flat_keys)
        self._values[layer_idx].index_put_((block_indices, slot_indices), flat_values)

    def read(
        self, sequence_id: str, layer_idx: int, num_tokens: int | None = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Read a layer's KV tensors in logical token order."""

        state = self._get_state(sequence_id)
        self._validate_layer(layer_idx)
        length = state.num_tokens if num_tokens is None else num_tokens
        if not isinstance(length, int) or not 0 <= length <= state.num_tokens:
            raise ValueError("num_tokens must be between 0 and the materialized length")
        if length == 0:
            shape = (0, self.config.num_kv_heads, self.config.head_dim)
            return (
                torch.empty(shape, dtype=self.config.dtype, device=self.config.device),
                torch.empty(shape, dtype=self.config.dtype, device=self.config.device),
            )
        block_count = self._blocks_needed(length)
        block_ids = torch.tensor(
            state.block_table[:block_count], dtype=torch.long, device=self.config.device
        )
        keys = self._keys[layer_idx].index_select(0, block_ids)
        values = self._values[layer_idx].index_select(0, block_ids)
        shape = (-1, self.config.num_kv_heads, self.config.head_dim)
        keys = keys.reshape(shape)[:length].contiguous()
        values = values.reshape(shape)[:length].contiguous()
        return keys, values

    def read_batch(
        self,
        sequence_ids: Tuple[str, ...],
        layer_idx: int,
        num_tokens: Tuple[int, ...] | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Tuple[int, ...]]:
        """Read multiple block tables into one padded batch tensor.

        The returned tensors have shape ``(batch, max_tokens, kv_heads, head_dim)``.
        Entries after each sequence's returned length are zeroed and must be
        ignored by the caller.
        """

        self._validate_layer(layer_idx)
        states = [self._get_state(sequence_id) for sequence_id in sequence_ids]
        lengths = tuple(state.num_tokens for state in states) if num_tokens is None else num_tokens
        if len(lengths) != len(states) or any(
            not isinstance(length, int) or length < 0 or length > state.num_tokens
            for length, state in zip(lengths, states)
        ):
            raise ValueError("num_tokens must match sequence_ids and fit materialized lengths")
        max_length = max(lengths, default=0)
        shape = (
            len(states),
            max_length,
            self.config.num_kv_heads,
            self.config.head_dim,
        )
        keys = torch.zeros(shape, dtype=self.config.dtype, device=self.config.device)
        values = torch.zeros_like(keys)
        if not states or max_length == 0:
            return keys, values, lengths
        max_blocks = max(len(state.block_table) for state in states)
        block_ids = torch.zeros(
            (len(states), max_blocks), dtype=torch.long, device=self.config.device
        )
        for row, state in enumerate(states):
            if state.block_table:
                block_ids[row, : len(state.block_table)] = torch.tensor(
                    state.block_table, dtype=torch.long, device=self.config.device
                )
        gathered_keys = self._keys[layer_idx].index_select(0, block_ids.reshape(-1))
        gathered_values = self._values[layer_idx].index_select(0, block_ids.reshape(-1))
        gathered_keys = gathered_keys.reshape(
            len(states),
            max_blocks * self.config.block_size,
            self.config.num_kv_heads,
            self.config.head_dim,
        )
        gathered_values = gathered_values.reshape(
            len(states),
            max_blocks * self.config.block_size,
            self.config.num_kv_heads,
            self.config.head_dim,
        )
        for row, length in enumerate(lengths):
            keys[row, :length].copy_(gathered_keys[row, :length])
            values[row, :length].copy_(gathered_values[row, :length])
        return keys, values, lengths

    def gather_blocks(
        self, sequence_ids: Tuple[str, ...], layer_idx: int
    ) -> Tuple[torch.Tensor, torch.Tensor, Tuple[int, ...]]:
        """Gather physical blocks without flattening them into compact sequences.

        The returned tensors have shape ``(batch, max_blocks, block_size,
        kv_heads, head_dim)``. Padding blocks are zero-filled and lengths tell
        a consumer how many logical tokens are valid for each row. This is the
        cache-facing primitive used by direct paged attention.
        """

        self._validate_layer(layer_idx)
        states = [self._get_state(sequence_id) for sequence_id in sequence_ids]
        max_blocks = max((len(state.block_table) for state in states), default=0)
        shape = (
            len(states),
            max_blocks,
            self.config.block_size,
            self.config.num_kv_heads,
            self.config.head_dim,
        )
        keys = torch.zeros(shape, dtype=self.config.dtype, device=self.config.device)
        values = torch.zeros_like(keys)
        if not states or max_blocks == 0:
            return keys, values, tuple(state.num_tokens for state in states)

        block_ids = torch.zeros(
            (len(states), max_blocks), dtype=torch.long, device=self.config.device
        )
        for row, state in enumerate(states):
            if state.block_table:
                block_ids[row, : len(state.block_table)] = torch.tensor(
                    state.block_table, dtype=torch.long, device=self.config.device
                )
        gathered_keys = self._keys[layer_idx].index_select(0, block_ids.reshape(-1))
        gathered_values = self._values[layer_idx].index_select(0, block_ids.reshape(-1))
        return (
            gathered_keys.reshape(shape),
            gathered_values.reshape(shape),
            tuple(state.num_tokens for state in states),
        )

    def _blocks_needed(self, num_tokens: int) -> int:
        if not isinstance(num_tokens, int) or num_tokens < 0:
            raise ValueError("num_tokens must be a non-negative integer")
        return ceil(num_tokens / self.config.block_size)

    def _reserve_blocks(
        self, count: int, protected_prefix: Tuple[str, Tuple[int, ...]] | None = None
    ) -> Tuple[int, ...]:
        if count > len(self._free_blocks):
            self._evict_prefix_entries(count - len(self._free_blocks), protected_prefix)
        if count > len(self._free_blocks):
            raise CacheCapacityError(
                f"Requested {count} blocks, but only {len(self._free_blocks)} remain"
            )
        blocks = tuple(self._free_blocks[-count:]) if count else ()
        if count:
            del self._free_blocks[-count:]
            for block in blocks:
                self._block_refcounts[block] = 1
        return blocks

    def _release_block(self, block: int) -> None:
        self._block_refcounts[block] -= 1
        if self._block_refcounts[block] == 0:
            self._free_blocks.append(block)
            self._free_blocks.sort(reverse=True)

    def _ensure_writable_block(self, state: _SequenceState, block_index: int) -> int:
        block = state.block_table[block_index]
        if self._block_refcounts[block] == 1:
            return block
        replacement = self._reserve_blocks(1)[0]
        self._keys[:, replacement].copy_(self._keys[:, block])
        self._values[:, replacement].copy_(self._values[:, block])
        self._release_block(block)
        state.block_table[block_index] = replacement
        return replacement

    def _longest_prefix(
        self, tokens: Tuple[int, ...], namespace: str, hit: bool = False
    ) -> Tuple[int, Tuple[int, ...]]:
        complete_tokens = len(tokens) - len(tokens) % self.config.block_size
        for end in range(complete_tokens, 0, -self.config.block_size):
            prefix = tuple(tokens[:end])
            entry = self._prefix_entries.get((namespace, prefix))
            if entry is not None:
                self._touch_prefix(entry, hit=hit)
                return end, entry.block_table
        return 0, ()

    def _touch_prefix(self, entry: _PrefixEntry, hit: bool = False) -> None:
        self._prefix_clock += 1
        entry.last_access = self._prefix_clock
        if hit:
            entry.hits += 1

    def _evict_prefix_entries(
        self, required_blocks: int, protected_prefix: Tuple[str, Tuple[int, ...]] | None
    ) -> None:
        """Evict least-recently-used entries until the requested blocks are free."""

        candidates = sorted(
            (
                (key, entry)
                for key, entry in self._prefix_entries.items()
                if key != protected_prefix
            ),
            key=lambda item: (item[1].hits * len(item[1].tokens), item[1].last_access),
        )
        for key, entry in candidates:
            if len(self._free_blocks) >= required_blocks:
                break
            self._prefix_entries.pop(key, None)
            for block in entry.block_table:
                self._release_block(block)
            self._prefix_evictions += 1

    def _get_state(self, sequence_id: str) -> _SequenceState:
        if sequence_id not in self._sequences:
            raise KeyError(f"Unknown sequence: {sequence_id}")
        return self._sequences[sequence_id]

    @staticmethod
    def _validate_namespace(namespace: str) -> str:
        """Validate and normalize a prefix-cache namespace."""

        if not isinstance(namespace, str) or not namespace.strip():
            raise ValueError("namespace must be a non-empty string")
        return namespace.strip()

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
        if not isinstance(layer_idx, int) or not 0 <= layer_idx < self.config.num_layers:
            raise IndexError(f"layer_idx must be between 0 and {self.config.num_layers - 1}")

"""Model backend implementations for the inference engine."""

import inspect
from contextlib import contextmanager
from time import perf_counter
from typing import Any, Dict, Iterator, List, Mapping, Optional, Tuple, cast

import torch
from transformers.models.llama.modeling_llama import (
    apply_rotary_pos_emb as apply_llama_rotary_pos_emb,
)
from transformers.models.gpt_neox.modeling_gpt_neox import apply_rotary_pos_emb

from ..cache import PagedKVCache
from ..paged_attention import paged_decode_attention
from ..sampling import Sampler
from ..speculative import LegacyPast, speculative_generate_with_cache
from .types import ModelBatchItem, SpeculativeDecodeResult


class _RetainedPast:
    """Preallocated per-request model KV storage for append-only decode."""

    def __init__(self, past: LegacyPast, capacity: int) -> None:
        length = past[0][0].shape[2]
        if capacity < length:
            raise ValueError("retained KV capacity cannot be smaller than its current length")
        self.length = length
        self.capacity = capacity
        layers = []
        for keys, values in past:
            key_buffer = torch.empty(
                (*keys.shape[:2], capacity, keys.shape[3]), dtype=keys.dtype, device=keys.device
            )
            value_buffer = torch.empty_like(key_buffer)
            key_buffer[:, :, :length, :].copy_(keys)
            value_buffer[:, :, :length, :].copy_(values)
            layers.append((key_buffer, value_buffer))
        self.layers: LegacyPast = tuple(layers)

    def view(self) -> LegacyPast:
        """Return the active prefix without copying the preallocated buffers."""

        return tuple(
            (keys[:, :, : self.length, :], values[:, :, : self.length, :])
            for keys, values in self.layers
        )

    def append(self, past: LegacyPast, position: int) -> None:
        """Append one or more current-token K/V tensors in place."""

        token_count = past[0][0].shape[2]
        if position != self.length or position + token_count > self.capacity:
            raise ValueError("retained KV append is not contiguous or exceeds capacity")
        for (target_keys, target_values), (keys, values) in zip(self.layers, past):
            target_keys[:, :, position : position + token_count, :].copy_(keys)
            target_values[:, :, position : position + token_count, :].copy_(values)
        self.length += token_count

    @property
    def allocated_bytes(self) -> int:
        """Return bytes occupied by the allocated buffers, including unused capacity."""

        return sum(
            tensor.numel() * tensor.element_size() for layer in self.layers for tensor in layer
        )

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Expose active layers for compatibility with legacy test/debug access."""

        return self.view()[index]

    def __iter__(self) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        return iter(self.view())


class _RetainedPastArena:
    """Shared token arena for append-only retained model KV state.

    The arena follows the fixed-block idea from PagedAttention, but exposes
    contiguous per-request views because Hugging Face models consume legacy
    ``past_key_values`` tensors.  Requests own spans in a token-addressed
    table; one ``index_copy_`` per layer can therefore append a decode batch
    instead of issuing one copy per request and layer.
    """

    def __init__(self, past: LegacyPast, initial_capacity: int) -> None:
        if initial_capacity <= 0:
            raise ValueError("retained KV arena capacity must be positive")
        self._layers: List[Tuple[torch.Tensor, torch.Tensor]] = []
        self._capacity = 0
        self._used_end = 0
        self._free_ranges: List[Tuple[int, int]] = []
        self._ensure_capacity(initial_capacity, past)

    def _ensure_capacity(self, required: int, template: LegacyPast) -> None:
        if required <= self._capacity:
            return
        new_capacity = max(required, max(1, self._capacity * 2))
        new_layers: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for old_layer, (keys, values) in zip(self._layers, template):
            key_buffer = torch.empty(
                (new_capacity, keys.shape[1], keys.shape[3]), dtype=keys.dtype, device=keys.device
            )
            value_buffer = torch.empty_like(key_buffer)
            if self._capacity:
                key_buffer[: self._capacity].copy_(old_layer[0])
                value_buffer[: self._capacity].copy_(old_layer[1])
            new_layers.append((key_buffer, value_buffer))
        if not self._layers:
            for keys, values in template:
                key_buffer = torch.empty(
                    (new_capacity, keys.shape[1], keys.shape[3]),
                    dtype=keys.dtype,
                    device=keys.device,
                )
                value_buffer = torch.empty_like(key_buffer)
                new_layers.append((key_buffer, value_buffer))
        self._layers = new_layers
        self._capacity = new_capacity

    def reserve(self, past: LegacyPast, capacity: int) -> "_ArenaRetainedPast":
        """Reserve a request span and copy its initial model KV into it."""

        length = past[0][0].shape[2]
        if capacity < length:
            raise ValueError("retained KV capacity cannot be smaller than its current length")
        start = self._take_span(capacity, past)
        for layer_idx, (keys, values) in enumerate(past):
            self._layers[layer_idx][0][start : start + length].copy_(keys[0].transpose(0, 1))
            self._layers[layer_idx][1][start : start + length].copy_(values[0].transpose(0, 1))
        return _ArenaRetainedPast(self, start, length, capacity)

    def _take_span(self, capacity: int, template: LegacyPast) -> int:
        for index, (start, size) in enumerate(self._free_ranges):
            if size < capacity:
                continue
            del self._free_ranges[index]
            if size > capacity:
                self._free_ranges.append((start + capacity, size - capacity))
            return start
        start = self._used_end
        self._ensure_capacity(start + capacity, template)
        self._used_end += capacity
        return start

    def release(self, retained: "_ArenaRetainedPast") -> None:
        self._free_ranges.append((retained.offset, retained.capacity))
        self._free_ranges = self._merge_free_ranges()

    def _merge_free_ranges(self) -> List[Tuple[int, int]]:
        merged: List[Tuple[int, int]] = []
        for start, size in sorted(self._free_ranges):
            if merged and merged[-1][0] + merged[-1][1] == start:
                previous_start, previous_size = merged[-1]
                merged[-1] = (previous_start, previous_size + size)
            else:
                merged.append((start, size))
        return merged

    def append_batch(
        self,
        updates: List[Tuple["_ArenaRetainedPast", LegacyPast, int]],
    ) -> None:
        """Append one-token updates with one indexed write per transformer layer."""

        if not updates:
            return
        for retained, _, position in updates:
            if position != retained.length or position >= retained.capacity:
                raise ValueError("retained KV append is not contiguous or exceeds capacity")
        for layer_idx in range(len(self._layers)):
            indices = torch.tensor(
                [retained.offset + position for retained, _, position in updates],
                dtype=torch.long,
                device=self._layers[layer_idx][0].device,
            )
            keys = torch.cat([past[layer_idx][0][:, :, 0, :] for _, past, _ in updates], dim=0)
            values = torch.cat([past[layer_idx][1][:, :, 0, :] for _, past, _ in updates], dim=0)
            self._layers[layer_idx][0].index_copy_(0, indices, keys)
            self._layers[layer_idx][1].index_copy_(0, indices, values)
        for retained, _, _ in updates:
            retained.length += 1

    @property
    def allocated_bytes(self) -> int:
        """Return bytes allocated by the shared arena, including free spans."""

        return sum(
            tensor.numel() * tensor.element_size() for layer in self._layers for tensor in layer
        )

    def view(self, retained: "_ArenaRetainedPast") -> LegacyPast:
        return tuple(
            (
                keys[retained.offset : retained.offset + retained.length]
                .transpose(0, 1)
                .unsqueeze(0),
                values[retained.offset : retained.offset + retained.length]
                .transpose(0, 1)
                .unsqueeze(0),
            )
            for keys, values in self._layers
        )


class _ArenaRetainedPast:
    """Request metadata pointing at one span in a shared retained KV arena."""

    def __init__(self, arena: _RetainedPastArena, offset: int, length: int, capacity: int) -> None:
        self.arena = arena
        self.offset = offset
        self.length = length
        self.capacity = capacity

    def view(self) -> LegacyPast:
        return self.arena.view(self)

    @property
    def allocated_bytes(self) -> int:
        return self.capacity * sum(
            keys.shape[1] * keys.shape[2] * keys.shape[3] * keys.element_size() * 2
            for keys, _ in self.view()
        )

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.view()[index]

    def __iter__(self) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        return iter(self.view())


class HuggingFaceBackend:
    """Correctness-first Hugging Face backend for the integrated scheduler.

    The adapter keeps per-request ``past_key_values`` and mirrors newly
    produced K/V tensors into ``PagedKVCache``. Decode requests are padded into
    one model forward pass, then compacted back to their real sequence lengths.
    """

    def __init__(
        self,
        model: Any,
        cache: PagedKVCache,
        sampler: Optional[Sampler] = None,
        use_direct_attention: bool = True,
        use_direct_llama: bool = False,
        use_direct_triton: bool = False,
        draft_model: Optional[Any] = None,
        direct_speculative_kv: bool = True,
        reuse_model_past: bool = False,
        append_model_past: bool = False,
        profile_stages: bool = False,
        retained_arena_min_batch_size: int = 10_000,
    ) -> None:
        self.model = model
        self.cache = cache
        self.sampler = sampler or Sampler(strategy="greedy")
        self.use_direct_attention = use_direct_attention
        self.use_direct_llama = use_direct_llama
        self.use_direct_triton = use_direct_triton
        if self.use_direct_triton:
            try:
                import triton  # noqa: F401
            except ImportError as error:
                raise RuntimeError(
                    "use_direct_triton requires the optional 'triton' dependency; "
                    "install nanoserve[triton] in a supported Linux x86_64 environment"
                ) from error
        self.draft_model = draft_model
        self.direct_speculative_kv = direct_speculative_kv
        self.reuse_model_past = reuse_model_past
        self.append_model_past = append_model_past
        self.profile_stages = profile_stages
        if retained_arena_min_batch_size <= 0:
            raise ValueError("retained_arena_min_batch_size must be positive")
        self.retained_arena_min_batch_size = retained_arena_min_batch_size
        self._stage_seconds: Dict[str, float] = {}
        self._fresh_prefill_requests: set[str] = set()
        self._model_past: Dict[str, LegacyPast | _RetainedPast | _ArenaRetainedPast] = {}
        self._retained_past_arena: Optional[_RetainedPastArena] = None
        self._retained_model_past_evictions = 0
        self._pending_speculative: Dict[
            str, Optional[Tuple[ModelBatchItem, Tuple[int, ...], LegacyPast]]
        ] = {}

    @property
    def speculative_available(self) -> bool:
        """Return whether this backend has a compatible draft model configured."""

        return self.draft_model is not None

    @property
    def retained_model_past_bytes(self) -> int:
        """Return bytes occupied by the retained per-request model KV mirror."""

        return sum(self._retained_past_bytes(past) for past in self._model_past.values())

    @staticmethod
    def _retained_past_bytes(
        past: LegacyPast | _RetainedPast | _ArenaRetainedPast,
    ) -> int:
        if isinstance(past, (_RetainedPast, _ArenaRetainedPast)):
            return past.allocated_bytes
        return sum(
            tensor.numel() * tensor.element_size()
            for keys, values in past
            for tensor in (keys, values)
        )

    @property
    def retained_model_past_requests(self) -> int:
        """Return the number of requests with retained model KV state."""

        return len(self._model_past)

    @property
    def retained_model_past_evictions(self) -> int:
        """Return the number of live retained mirrors evicted since initialization."""

        return self._retained_model_past_evictions

    @property
    def retains_model_past(self) -> bool:
        """Return whether this backend keeps a model-side KV mirror per request."""

        return self.reuse_model_past

    @property
    def preallocates_retained_model_past(self) -> bool:
        """Return whether retained model KV allocates the admitted maximum upfront."""

        return self.reuse_model_past and self.append_model_past

    @property
    def stage_metrics(self) -> Mapping[str, float]:
        """Return synchronized stage timings collected when profiling is enabled."""

        return dict(self._stage_seconds)

    @contextmanager
    def _measure_stage(self, name: str) -> Iterator[None]:
        """Measure one backend stage, synchronizing CUDA only in profile mode."""

        if not self.profile_stages:
            yield
            return
        device = torch.device(self.model.device)
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.model.device)
        started = perf_counter()
        try:
            yield
        finally:
            if device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.synchronize(self.model.device)
            self._stage_seconds[name] = self._stage_seconds.get(name, 0.0) + (
                perf_counter() - started
            )

    def retained_model_past_bytes_for_tokens(self, token_count: int) -> int:
        """Estimate model-side KV bytes for a retained sequence length.

        The estimate uses the authoritative cache dimensions and dtype because
        the retained legacy KV tensors use the same model output dimensions.
        """

        if token_count < 0:
            raise ValueError("token_count must be non-negative")
        config = self.cache.config
        try:
            model_dtype = next(self.model.model.parameters()).dtype
        except (AttributeError, StopIteration):
            model_dtype = config.dtype
        bytes_per_token = (
            config.num_layers
            * config.num_kv_heads
            * config.head_dim
            * 2
            * torch.empty((), dtype=model_dtype).element_size()
        )
        return token_count * bytes_per_token

    @torch.no_grad()
    def prefill(self, batch: Tuple[ModelBatchItem, ...]) -> None:
        """Run prompt chunks and persist their K/V tensors in the paged cache."""

        groups: Dict[Tuple[int, int], List[ModelBatchItem]] = {}
        for item in batch:
            groups.setdefault((len(item.token_ids), item.sequence_length), []).append(item)
        for group in groups.values():
            with self._measure_stage("prefill"):
                self._prefill_group(tuple(group))
            self._fresh_prefill_requests.update(item.request_id for item in group)

    @torch.no_grad()
    def decode(self, batch: Tuple[ModelBatchItem, ...]) -> Mapping[str, int]:
        """Run one decode token per request and return sampled token IDs."""

        if not batch:
            return {}
        if self.use_direct_attention and self._supports_direct_gpt_neox():
            direct_tokens = self._decode_gpt_neox_paged(batch)
            self._fresh_prefill_requests.difference_update(item.request_id for item in batch)
            return direct_tokens
        if self.use_direct_attention and self.use_direct_llama and self._supports_direct_llama():
            direct_tokens = self._decode_llama_paged(batch)
            self._fresh_prefill_requests.difference_update(item.request_id for item in batch)
            return direct_tokens
        first_decode = self._fresh_prefill_requests.intersection(item.request_id for item in batch)
        use_shared_arena = len(batch) >= self.retained_arena_min_batch_size
        if self.reuse_model_past and self.append_model_past and use_shared_arena:
            self._promote_retained_batch_to_arena(batch)
        past_lengths = tuple(
            (
                max(0, item.sequence_length - 1)
                if item.request_id in first_decode
                and not (
                    self.reuse_model_past
                    and self.append_model_past
                    and item.request_id in self._model_past
                )
                else item.sequence_length
            )
            for item in batch
        )
        with self._measure_stage("cache_reconstruction"):
            if self.reuse_model_past:
                past_by_request = []
                for item, length in zip(batch, past_lengths):
                    retained = self._model_past.get(item.request_id)
                    past = retained.view() if hasattr(retained, "view") else retained
                    if past is None:
                        past = self._past_batch_from_cache((item,), (length,))[0]
                    else:
                        past = self._slice_past(past, length)
                    past_by_request.append(past)
            else:
                past_by_request = self._past_batch_from_cache(batch, past_lengths)
        past_key_values, lengths = self._pad_past(past_by_request)
        past_key_values = self._as_model_cache(self.model.model, past_key_values)
        max_length = max(lengths)
        input_ids = torch.tensor(
            [item.token_ids for item in batch],
            device=self.model.device,
            dtype=torch.long,
        )
        length_tensor = torch.tensor(lengths, device=self.model.device, dtype=torch.long)
        attention_positions = torch.arange(
            max_length + 1, device=self.model.device, dtype=torch.long
        )
        attention_mask = (attention_positions.unsqueeze(0) < length_tensor.unsqueeze(1)).to(
            dtype=torch.long
        )
        attention_mask[:, max_length] = 1
        position_ids = length_tensor.unsqueeze(1)
        with self._measure_stage("decode_forward"):
            outputs = self.model.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=True,
            )
        legacy_past = self._as_legacy_past(outputs.past_key_values)
        with self._measure_stage("sampling"):
            sampled_tokens = torch.stack(
                [
                    (item.sampler or self.sampler)
                    .sample(outputs.logits[row : row + 1, -1, :])
                    .reshape(())
                    for row, item in enumerate(batch)
                ]
            )
        if self.reuse_model_past:
            with self._measure_stage("cache_compaction"):
                arena_updates: List[Tuple[_ArenaRetainedPast, LegacyPast, int]] = []
                for row, item in enumerate(batch):
                    current = tuple(
                        (
                            keys[row : row + 1, :, max_length : max_length + 1, :],
                            values[row : row + 1, :, max_length : max_length + 1, :],
                        )
                        for keys, values in legacy_past
                    )
                    retained = self._model_past.get(item.request_id)
                    if isinstance(retained, _ArenaRetainedPast):
                        arena_updates.append((retained, current, lengths[row]))
                    elif isinstance(retained, _RetainedPast):
                        retained.append(current, lengths[row])
                    else:
                        compact_past = self._compact_past(
                            legacy_past, row, lengths[row], max_length
                        )
                        if self.append_model_past:
                            capacity = lengths[row] + 1 + item.remaining_tokens
                            self._store_model_past(
                                item,
                                compact_past,
                                capacity=capacity,
                                use_arena=use_shared_arena,
                            )
                        else:
                            self._model_past[item.request_id] = compact_past
                if arena_updates:
                    if self._retained_past_arena is None:
                        raise RuntimeError(
                            "retained KV arena is unavailable for an arena-backed state"
                        )
                    self._retained_past_arena.append_batch(arena_updates)
        with self._measure_stage("cache_write"):
            sequence_ids = tuple(item.request_id for item in batch)
            start_positions = tuple(item.sequence_length for item in batch)
            for layer_idx, (keys, values) in enumerate(legacy_past):
                key_batch = (
                    keys[:, :, max_length : max_length + 1, :]
                    .transpose(1, 2)
                    .contiguous()
                    .to(dtype=self.cache.config.dtype)
                )
                value_batch = (
                    values[:, :, max_length : max_length + 1, :]
                    .transpose(1, 2)
                    .contiguous()
                    .to(dtype=self.cache.config.dtype)
                )
                self.cache.write_batch(
                    sequence_ids,
                    layer_idx,
                    start_positions,
                    key_batch,
                    value_batch,
                )
        self._fresh_prefill_requests.difference_update(item.request_id for item in batch)
        return {item.request_id: int(sampled_tokens[row].item()) for row, item in enumerate(batch)}

    @torch.no_grad()
    def decode_speculative(
        self, batch: Tuple[ModelBatchItem, ...], max_draft_tokens: int
    ) -> Mapping[str, SpeculativeDecodeResult]:
        """Verify bounded speculative windows and defer KV commit to scheduler."""

        results: Dict[str, SpeculativeDecodeResult] = {}
        for item in batch:
            if self.draft_model is None:
                token = self.decode((item,))[item.request_id]
                results[item.request_id] = SpeculativeDecodeResult((token,), 0, 0, 0)
                self._pending_speculative[item.request_id] = None
                continue
            context = item.context_tokens
            if not context:
                raise ValueError("speculative decode requires full context_tokens")
            prompt = torch.tensor([context], device=self.model.device, dtype=torch.long)
            generated, stats, target_past = speculative_generate_with_cache(
                self.model,
                self.draft_model,
                prompt,
                max_new_tokens=min(item.remaining_tokens, max_draft_tokens + 1),
                draft_tokens=max_draft_tokens,
                eos_token_id=item.eos_token_id,
                sampler=item.sampler or self.sampler,
            )
            tokens = tuple(int(token) for token in generated[0, len(context) :].tolist())
            if not tokens:
                raise RuntimeError("speculative decoder produced no token")
            results[item.request_id] = SpeculativeDecodeResult(
                tokens,
                stats.draft_tokens,
                stats.accepted_tokens,
                stats.fallback_tokens,
            )
            self._pending_speculative[item.request_id] = (item, tokens, target_past)
        return results

    @torch.no_grad()
    def commit_speculative(self, item: ModelBatchItem, tokens: Tuple[int, ...]) -> None:
        """Materialize verified tokens into authoritative paged KV storage."""

        pending = self._pending_speculative.pop(item.request_id, None)
        if pending is None:
            return
        pending_item, pending_tokens, target_past = pending
        if pending_tokens != tokens or pending_item.sequence_length != item.sequence_length:
            raise ValueError("speculative commit does not match verified backend state")
        if len(target_past) != self.cache.config.num_layers:
            raise ValueError("speculative target cache has an incompatible layer count")
        if not self.direct_speculative_kv:
            commit_item = ModelBatchItem(
                request_id=item.request_id,
                token_ids=tokens,
                block_table=self.cache.get_block_table(item.request_id),
                sequence_length=item.sequence_length,
                sampler=item.sampler,
            )
            self._prefill_group((commit_item,))
            return
        self._write_new_kv(item, target_past, len(tokens))

    def _supports_direct_gpt_neox(self) -> bool:
        """Return whether the wrapped model exposes the GPT-NeoX internals we use."""

        model = getattr(self.model, "model", None)
        return hasattr(model, "gpt_neox") and (
            hasattr(model, "embed_out") or hasattr(model, "lm_head")
        )

    def _supports_direct_llama(self) -> bool:
        """Return whether the wrapped model exposes the Llama internals we use."""

        model = getattr(self.model, "model", None)
        transformer = getattr(model, "model", model)
        return (
            hasattr(transformer, "layers")
            and hasattr(transformer, "embed_tokens")
            and hasattr(model, "lm_head")
        )

    @staticmethod
    def _as_model_cache(model: Any, past_key_values: Any) -> Any:
        """Adapt legacy KV tuples to the installed Transformers cache contract."""

        if past_key_values is None or (
            hasattr(past_key_values, "update") and hasattr(past_key_values, "get_seq_length")
        ):
            return past_key_values
        try:
            from transformers.cache_utils import DynamicCache
        except ImportError:
            return past_key_values
        if hasattr(DynamicCache, "from_legacy_cache"):
            return DynamicCache.from_legacy_cache(past_key_values)
        try:
            return DynamicCache(
                ddp_cache_data=past_key_values,
                config=getattr(model, "config", None),
            )
        except TypeError:
            return DynamicCache(ddp_cache_data=past_key_values)

    @staticmethod
    def _resolve_rotary_embedding(attention: Any, transformer: Any) -> Any:
        """Resolve GPT-NeoX rotary embeddings across Transformers versions."""

        rotary_embedding = getattr(attention, "rotary_emb", None)
        if rotary_embedding is None:
            rotary_embedding = getattr(transformer, "rotary_emb", None)
        if rotary_embedding is None and hasattr(attention, "_init_rope"):
            attention._init_rope()
            rotary_embedding = getattr(attention, "rotary_emb", None)
        if rotary_embedding is None:
            raise AttributeError("GPT-NeoX model exposes no compatible rotary embedding")
        return rotary_embedding

    def _decode_gpt_neox_paged(self, batch: Tuple[ModelBatchItem, ...]) -> Mapping[str, int]:
        """Decode GPT-NeoX directly against paged blocks.

        This mirrors the Hugging Face GPT-NeoX layer computation, but replaces
        compact ``past_key_values`` attention with the reference paged kernel.
        It is intentionally architecture-specific until other model families
        have equivalent correctness tests.
        """

        hf_model = self.model.model
        transformer = hf_model.gpt_neox
        lengths = tuple(max(0, item.sequence_length - 1) for item in batch)
        input_ids = torch.tensor(
            [item.token_ids for item in batch],
            device=self.model.device,
            dtype=torch.long,
        )
        position_ids = torch.tensor(lengths, device=self.model.device, dtype=torch.long).unsqueeze(
            1
        )
        hidden_states = transformer.emb_dropout(transformer.embed_in(input_ids))
        current_keys = []
        current_values = []
        for layer_idx, layer in enumerate(transformer.layers):
            attention = layer.attention
            num_attention_heads = getattr(
                attention, "num_attention_heads", hf_model.config.num_attention_heads
            )
            head_size = getattr(
                attention,
                "head_size",
                hf_model.config.hidden_size // num_attention_heads,
            )
            norm_factor = getattr(attention, "norm_factor", head_size**-0.5)
            residual = hidden_states
            normalized = layer.input_layernorm(hidden_states)
            qkv = attention.query_key_value(normalized)
            qkv_shape = qkv.size()[:-1] + (num_attention_heads, 3 * head_size)
            qkv = qkv.view(*qkv_shape)
            query = qkv[..., :head_size].permute(0, 2, 1, 3)
            key = qkv[..., head_size : 2 * head_size].permute(0, 2, 1, 3)
            value = qkv[..., 2 * head_size :].permute(0, 2, 1, 3)

            query_rot = query[..., : attention.rotary_ndims]
            query_pass = query[..., attention.rotary_ndims :]
            key_rot = key[..., : attention.rotary_ndims]
            key_pass = key[..., attention.rotary_ndims :]
            rotary_embedding = self._resolve_rotary_embedding(attention, transformer)
            rotary_parameters = inspect.signature(rotary_embedding.forward).parameters
            if "seq_len" in rotary_parameters:
                cos, sin = rotary_embedding(value, seq_len=max(lengths, default=0) + 1)
            else:
                cos, sin = rotary_embedding(value, position_ids)
            apply_parameters = inspect.signature(apply_rotary_pos_emb).parameters
            if "position_ids" in apply_parameters:
                query, key = apply_rotary_pos_emb(query_rot, key_rot, cos, sin, position_ids)
            else:
                query, key = apply_rotary_pos_emb(query_rot, key_rot, cos, sin)
            query = torch.cat((query, query_pass), dim=-1)
            key = torch.cat((key, key_pass), dim=-1)

            sequence_ids = tuple(item.request_id for item in batch)
            key_blocks, value_blocks, _ = self.cache.gather_blocks(sequence_ids, layer_idx)
            attention_output = paged_decode_attention(
                query,
                key_blocks.to(dtype=query.dtype),
                value_blocks.to(dtype=value.dtype),
                lengths,
                self.cache.config.block_size,
                scale=norm_factor,
                current_keys=key,
                current_values=value,
                use_sdpa=not self.use_direct_triton,
                use_triton=self.use_direct_triton,
            )
            attention_output = (
                attention_output.permute(0, 2, 1, 3)
                .contiguous()
                .view(
                    attention_output.shape[0],
                    attention_output.shape[2],
                    num_attention_heads * head_size,
                )
            )
            attention_output = attention.dense(attention_output)
            attention_output = layer.post_attention_dropout(attention_output)
            if layer.use_parallel_residual:
                mlp_output = layer.mlp(layer.post_attention_layernorm(hidden_states))
                mlp_output = layer.post_mlp_dropout(mlp_output)
                hidden_states = mlp_output + attention_output + residual
            else:
                attention_output = attention_output + residual
                mlp_output = layer.mlp(layer.post_attention_layernorm(attention_output))
                mlp_output = layer.post_mlp_dropout(mlp_output)
                hidden_states = mlp_output + attention_output
            current_keys.append(key)
            current_values.append(value)

        hidden_states = transformer.final_layer_norm(hidden_states)
        output_head = getattr(hf_model, "embed_out", None)
        if output_head is None:
            output_head = getattr(hf_model, "lm_head", None)
        if output_head is None:
            raise AttributeError("GPT-NeoX model has no supported output projection")
        logits = output_head(hidden_states)
        tokens = torch.stack(
            [
                (item.sampler or self.sampler).sample(logits[row : row + 1, -1, :]).reshape(())
                for row, item in enumerate(batch)
            ]
        )
        sequence_ids = tuple(item.request_id for item in batch)
        start_positions = tuple(max(0, item.sequence_length - 1) for item in batch)
        for layer_idx, (keys, values) in enumerate(zip(current_keys, current_values)):
            self.cache.write_batch(
                sequence_ids,
                layer_idx,
                start_positions,
                keys.transpose(1, 2).contiguous().to(self.cache.config.dtype),
                values.transpose(1, 2).contiguous().to(self.cache.config.dtype),
            )
        return {item.request_id: int(tokens[row].item()) for row, item in enumerate(batch)}

    def _decode_llama_paged(self, batch: Tuple[ModelBatchItem, ...]) -> Mapping[str, int]:
        """Decode Llama requests directly against block-addressed KV storage."""

        hf_model = self.model.model
        transformer = hf_model.model
        lengths = tuple(max(0, item.sequence_length - 1) for item in batch)
        input_ids = torch.tensor(
            [item.token_ids for item in batch],
            device=self.model.device,
            dtype=torch.long,
        )
        position_ids = torch.tensor(lengths, device=self.model.device, dtype=torch.long).unsqueeze(
            1
        )
        hidden_states = transformer.embed_tokens(input_ids)
        current_keys = []
        current_values = []
        for layer_idx, layer in enumerate(transformer.layers):
            attention = layer.self_attn
            residual = hidden_states
            normalized = layer.input_layernorm(hidden_states)
            query = attention.q_proj(normalized)
            key = attention.k_proj(normalized)
            value = attention.v_proj(normalized)
            query = query.view(len(batch), 1, attention.num_heads, attention.head_dim).transpose(
                1, 2
            )
            key = key.view(
                len(batch), 1, attention.num_key_value_heads, attention.head_dim
            ).transpose(1, 2)
            value = value.view(
                len(batch), 1, attention.num_key_value_heads, attention.head_dim
            ).transpose(1, 2)
            cos, sin = attention.rotary_emb(value, position_ids)
            query, key = apply_llama_rotary_pos_emb(query, key, cos, sin)
            sequence_ids = tuple(item.request_id for item in batch)
            key_blocks, value_blocks, _ = self.cache.gather_blocks(sequence_ids, layer_idx)
            attention_output = paged_decode_attention(
                query,
                key_blocks.to(dtype=query.dtype),
                value_blocks.to(dtype=value.dtype),
                lengths,
                self.cache.config.block_size,
                scale=attention.head_dim**-0.5,
                current_keys=key,
                current_values=value,
                use_sdpa=not self.use_direct_triton,
                use_triton=self.use_direct_triton,
            )
            attention_output = (
                attention_output.transpose(1, 2)
                .contiguous()
                .view(len(batch), 1, attention.num_heads * attention.head_dim)
            )
            attention_output = attention.o_proj(attention_output)
            hidden_states = residual + attention_output
            residual = hidden_states
            hidden_states = layer.post_attention_layernorm(hidden_states)
            hidden_states = layer.mlp(hidden_states)
            hidden_states = residual + hidden_states
            current_keys.append(key)
            current_values.append(value)

        hidden_states = transformer.norm(hidden_states)
        logits = hf_model.lm_head(hidden_states)
        tokens = torch.stack(
            [
                (item.sampler or self.sampler).sample(logits[row : row + 1, -1, :]).reshape(())
                for row, item in enumerate(batch)
            ]
        )
        sequence_ids = tuple(item.request_id for item in batch)
        start_positions = tuple(max(0, item.sequence_length - 1) for item in batch)
        for layer_idx, (keys, values) in enumerate(zip(current_keys, current_values)):
            self.cache.write_batch(
                sequence_ids,
                layer_idx,
                start_positions,
                keys.transpose(1, 2).contiguous().to(self.cache.config.dtype),
                values.transpose(1, 2).contiguous().to(self.cache.config.dtype),
            )
        return {item.request_id: int(tokens[row].item()) for row, item in enumerate(batch)}

    def _pad_past(
        self, past_by_request: List[Any]
    ) -> Tuple[Optional[Tuple[Tuple[torch.Tensor, torch.Tensor], ...]], List[int]]:
        lengths = [0 if past is None else past[0][0].shape[2] for past in past_by_request]
        if not any(lengths):
            return None, lengths
        max_length = max(lengths)
        layer_count = self.cache.config.num_layers
        padded_layers = []
        for layer_idx in range(layer_count):
            keys = []
            values = []
            for past in past_by_request:
                if past is None:
                    key = torch.empty(
                        (
                            1,
                            self.cache.config.num_kv_heads,
                            0,
                            self.cache.config.head_dim,
                        ),
                        dtype=self.cache.config.dtype,
                        device=self.cache.config.device,
                    )
                    value = torch.empty_like(key)
                else:
                    key, value = past[layer_idx]
                padding = max_length - key.shape[2]
                if padding:
                    key = torch.nn.functional.pad(key, (0, 0, 0, padding))
                    value = torch.nn.functional.pad(value, (0, 0, 0, padding))
                keys.append(key)
                values.append(value)
            padded_layers.append((torch.cat(keys, dim=0), torch.cat(values, dim=0)))
        return tuple(padded_layers), lengths

    def _prefill_group(self, batch: Tuple[ModelBatchItem, ...]) -> None:
        """Prefill compatible chunks in one forward pass."""

        if len(batch) == 1:
            item = batch[0]
            input_ids = torch.tensor([item.token_ids], device=self.model.device, dtype=torch.long)
            past = self._past_batch_from_cache((item,))[0]
            past = self._as_model_cache(self.model.model, past)
            attention_length = item.sequence_length + len(item.token_ids)
            attention_mask = torch.ones(
                (1, attention_length), device=self.model.device, dtype=torch.long
            )
            outputs = self.model.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                past_key_values=past,
                use_cache=True,
            )
            legacy_past = self._as_legacy_past(outputs.past_key_values)
            self._write_new_kv(item, legacy_past, len(item.token_ids))
            if self.reuse_model_past:
                self._store_model_past(item, legacy_past, use_arena=False)
            return

        past_by_request = self._past_batch_from_cache(batch)
        if any(past is None for past in past_by_request) and not all(
            past is None for past in past_by_request
        ):
            for item in batch:
                self._prefill_group((item,))
            return
        past_key_values = None
        if past_by_request[0] is not None:
            non_null_past = cast(
                List[Tuple[Tuple[torch.Tensor, torch.Tensor], ...]], past_by_request
            )
            past_key_values = tuple(
                (
                    torch.cat([past[layer_idx][0] for past in non_null_past], dim=0),
                    torch.cat([past[layer_idx][1] for past in non_null_past], dim=0),
                )
                for layer_idx in range(self.cache.config.num_layers)
            )
        past_key_values = self._as_model_cache(self.model.model, past_key_values)
        input_ids = torch.tensor(
            [item.token_ids for item in batch],
            device=self.model.device,
            dtype=torch.long,
        )
        attention_length = batch[0].sequence_length + len(batch[0].token_ids)
        attention_mask = torch.ones(
            (len(batch), attention_length), device=self.model.device, dtype=torch.long
        )
        outputs = self.model.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=True,
        )
        legacy_past = self._as_legacy_past(outputs.past_key_values)
        for row, item in enumerate(batch):
            row_past = tuple(
                (keys[row : row + 1], values[row : row + 1]) for keys, values in legacy_past
            )
            self._write_new_kv(item, row_past, len(item.token_ids))
            if self.reuse_model_past:
                self._store_model_past(item, row_past, use_arena=False)

    def _store_model_past(
        self,
        item: ModelBatchItem,
        past: LegacyPast,
        capacity: Optional[int] = None,
        use_arena: bool = True,
    ) -> None:
        """Store model KV using either legacy tensors or append-only capacity."""

        if not self.append_model_past:
            self._model_past[item.request_id] = past
            return
        length = past[0][0].shape[2]
        retained_capacity = length + item.remaining_tokens if capacity is None else capacity
        if not use_arena:
            self._model_past[item.request_id] = _RetainedPast(past, retained_capacity)
            return
        if self._retained_past_arena is None:
            self._retained_past_arena = _RetainedPastArena(past, retained_capacity)
        self._model_past[item.request_id] = self._retained_past_arena.reserve(
            past, retained_capacity
        )

    def _promote_retained_batch_to_arena(self, batch: Tuple[ModelBatchItem, ...]) -> None:
        """Migrate a high-concurrency retained batch into shared storage once."""

        retained_states = [self._model_past.get(item.request_id) for item in batch]
        if not retained_states or all(
            isinstance(state, _ArenaRetainedPast) for state in retained_states
        ):
            return
        if not all(isinstance(state, _RetainedPast) for state in retained_states):
            return
        first_state = cast(_RetainedPast, retained_states[0])
        if self._retained_past_arena is None:
            self._retained_past_arena = _RetainedPastArena(
                first_state.view(), sum(state.capacity for state in retained_states)
            )
        for item, state in zip(batch, retained_states):
            retained = cast(_RetainedPast, state)
            arena_state = self._retained_past_arena.reserve(retained.view(), retained.capacity)
            self._model_past[item.request_id] = arena_state

    @staticmethod
    def _as_legacy_past(
        past_key_values: Any,
    ) -> Tuple[Tuple[torch.Tensor, torch.Tensor], ...]:
        """Normalize legacy and modern Transformers cache containers."""

        if hasattr(past_key_values, "to_legacy_cache"):
            past_key_values = past_key_values.to_legacy_cache()
        if isinstance(past_key_values, (tuple, list)):
            return tuple((layer[0], layer[1]) for layer in past_key_values)
        layers = getattr(past_key_values, "layers", None)
        if layers is not None:
            return tuple((layer.keys, layer.values) for layer in layers)
        raise TypeError("Hugging Face backend requires a supported cache container")

    @staticmethod
    def _compact_past(
        past_key_values: Any, row: int, sequence_length: int, padded_length: int
    ) -> Tuple[Tuple[torch.Tensor, torch.Tensor], ...]:
        compact = []
        for keys, values in past_key_values:
            current_key = keys[row : row + 1, :, padded_length : padded_length + 1, :]
            current_value = values[row : row + 1, :, padded_length : padded_length + 1, :]
            past_key = keys[row : row + 1, :, :sequence_length, :]
            past_value = values[row : row + 1, :, :sequence_length, :]
            compact.append(
                (
                    torch.cat((past_key, current_key), dim=2).contiguous(),
                    torch.cat((past_value, current_value), dim=2).contiguous(),
                )
            )
        return tuple(compact)

    @staticmethod
    def _slice_past(past_key_values: LegacyPast, sequence_length: int) -> LegacyPast:
        """Return a prefix of retained KV state for first-token correction."""

        return tuple(
            (
                keys[:, :, :sequence_length, :].contiguous(),
                values[:, :, :sequence_length, :].contiguous(),
            )
            for keys, values in past_key_values
        )

    def release(self, request_id: str) -> None:
        """Drop model-side past state for a terminal request."""

        self._fresh_prefill_requests.discard(request_id)
        self._pending_speculative.pop(request_id, None)
        retained = self._model_past.pop(request_id, None)
        if isinstance(retained, _ArenaRetainedPast):
            retained.arena.release(retained)

    def evict_model_past(self, request_id: str) -> None:
        """Drop a live retained mirror; the authoritative paged cache remains intact."""

        if request_id in self._model_past:
            retained = self._model_past.pop(request_id)
            if isinstance(retained, _ArenaRetainedPast):
                retained.arena.release(retained)
            self._retained_model_past_evictions += 1

    def _past_batch_from_cache(
        self,
        batch: Tuple[ModelBatchItem, ...],
        lengths: Tuple[int, ...] | None = None,
    ) -> List[Tuple[Tuple[torch.Tensor, torch.Tensor], ...] | None]:
        """Reconstruct model past states from authoritative paged storage."""

        lengths = tuple(item.sequence_length for item in batch) if lengths is None else lengths
        if not batch or max(lengths, default=0) == 0:
            return [None for _ in batch]
        sequence_ids = tuple(item.request_id for item in batch)
        if len(batch) == 1:
            keys_by_layer = []
            values_by_layer = []
            sequence_id = sequence_ids[0]
            length = lengths[0]
            for layer_idx in range(self.cache.config.num_layers):
                keys, values = self.cache.read(sequence_id, layer_idx, length)
                keys_by_layer.append(keys.transpose(0, 1).unsqueeze(0).contiguous())
                values_by_layer.append(values.transpose(0, 1).unsqueeze(0).contiguous())
            return [tuple(zip(keys_by_layer, values_by_layer))]
        layer_batches = [
            self.cache.read_batch(sequence_ids, layer_idx, lengths)
            for layer_idx in range(self.cache.config.num_layers)
        ]
        past_by_request: List[List[Tuple[torch.Tensor, torch.Tensor]]] = [[] for _ in batch]
        for keys, values, _ in layer_batches:
            for row, length in enumerate(lengths):
                past_by_request[row].append(
                    (
                        keys[row, :length].transpose(0, 1).unsqueeze(0).contiguous(),
                        values[row, :length].transpose(0, 1).unsqueeze(0).contiguous(),
                    )
                )
        return [
            tuple(layers) if length else None for layers, length in zip(past_by_request, lengths)
        ]

    def _write_new_kv(self, item: ModelBatchItem, past_key_values: Any, token_count: int) -> None:
        past_key_values = HuggingFaceBackend._as_legacy_past(past_key_values)
        for layer_idx, layer_past in enumerate(past_key_values):
            if len(layer_past) != 2:
                raise ValueError("Each past_key_values layer must contain key and value")
            keys, values = layer_past
            key_slice = keys[0, :, -token_count:, :].transpose(0, 1).contiguous()
            value_slice = values[0, :, -token_count:, :].transpose(0, 1).contiguous()
            self.cache.write(
                item.request_id,
                layer_idx,
                item.sequence_length,
                key_slice.to(dtype=self.cache.config.dtype),
                value_slice.to(dtype=self.cache.config.dtype),
            )

"""Integrated prefill/decode scheduling with paged-cache ownership."""

from dataclasses import dataclass, field
from enum import Enum
import inspect
from statistics import median
from time import perf_counter
from typing import Any, Dict, List, Mapping, Optional, Protocol, Tuple

import torch
from transformers.models.gpt_neox.modeling_gpt_neox import apply_rotary_pos_emb

from .cache import CacheCapacityError, PagedKVCache
from .paged_attention import paged_decode_attention
from .sampling import Sampler


class RequestPhase(str, Enum):
    """Lifecycle phase for an integrated inference request."""

    WAITING = "waiting"
    PREFILL = "prefill"
    DECODE = "decode"
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    FAILED = "failed"


@dataclass(frozen=True)
class ModelBatchItem:
    """Immutable input supplied to a model backend."""

    request_id: str
    token_ids: Tuple[int, ...]
    block_table: Tuple[int, ...]
    sequence_length: int
    sampler: Optional[Sampler] = None


class InferenceBackend(Protocol):
    """Backend contract required by the integrated scheduler."""

    def prefill(self, batch: Tuple[ModelBatchItem, ...]) -> None:
        """Process prompt chunks and update the backend's model state."""

    def decode(self, batch: Tuple[ModelBatchItem, ...]) -> Mapping[str, int]:
        """Return one next token for every decode item."""

    def release(self, request_id: str) -> None:
        """Release model-side state for a terminal request."""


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
    ) -> None:
        self.model = model
        self.cache = cache
        self.sampler = sampler or Sampler(strategy="greedy")

    @torch.no_grad()
    def prefill(self, batch: Tuple[ModelBatchItem, ...]) -> None:
        """Run prompt chunks and persist their K/V tensors in the paged cache."""

        groups: Dict[Tuple[int, int], List[ModelBatchItem]] = {}
        for item in batch:
            groups.setdefault((len(item.token_ids), item.sequence_length), []).append(item)
        for group in groups.values():
            self._prefill_group(tuple(group))

    @torch.no_grad()
    def decode(self, batch: Tuple[ModelBatchItem, ...]) -> Mapping[str, int]:
        """Run one decode token per request and return sampled token IDs."""

        if not batch:
            return {}
        if self._supports_direct_gpt_neox():
            return self._decode_gpt_neox_paged(batch)
        past_by_request = self._past_batch_from_cache(batch)
        past_key_values, lengths = self._pad_past(past_by_request)
        max_length = max(lengths)
        input_ids = torch.tensor(
            [item.token_ids for item in batch], device=self.model.device, dtype=torch.long
        )
        attention_mask = torch.zeros(
            (len(batch), max_length + 1), device=self.model.device, dtype=torch.long
        )
        position_ids = torch.empty((len(batch), 1), device=self.model.device, dtype=torch.long)
        for row, length in enumerate(lengths):
            attention_mask[row, :length] = 1
            attention_mask[row, max_length] = 1
            position_ids[row, 0] = length
        outputs = self.model.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=True,
        )
        legacy_past = self._as_legacy_past(outputs.past_key_values)
        tokens = torch.stack(
            [
                (item.sampler or self.sampler)
                .sample(outputs.logits[row : row + 1, -1, :])
                .reshape(())
                for row, item in enumerate(batch)
            ]
        )
        for row, item in enumerate(batch):
            compact_past = self._compact_past(legacy_past, row, lengths[row], max_length)
            self._write_new_kv(item, compact_past, 1)
        return {item.request_id: int(tokens[row].item()) for row, item in enumerate(batch)}

    def _supports_direct_gpt_neox(self) -> bool:
        """Return whether the wrapped model exposes the GPT-NeoX internals we use."""

        model = getattr(self.model, "model", None)
        return hasattr(model, "gpt_neox") and (
            hasattr(model, "embed_out") or hasattr(model, "lm_head")
        )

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
            [item.token_ids for item in batch], device=self.model.device, dtype=torch.long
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
                attention, "head_size", hf_model.config.hidden_size // num_attention_heads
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
        for layer_idx, (keys, values) in enumerate(zip(current_keys, current_values)):
            for row, item in enumerate(batch):
                self.cache.write(
                    item.request_id,
                    layer_idx,
                    max(0, item.sequence_length - 1),
                    keys[row, :, 0, :].unsqueeze(0).contiguous().to(self.cache.config.dtype),
                    values[row, :, 0, :].unsqueeze(0).contiguous().to(self.cache.config.dtype),
                )
        return {item.request_id: int(tokens[row].item()) for row, item in enumerate(batch)}

    def _pad_past(
        self, past_by_request: List[Any]
    ) -> Tuple[Tuple[Tuple[torch.Tensor, torch.Tensor], ...], List[int]]:
        lengths = [past[0][0].shape[2] for past in past_by_request]
        max_length = max(lengths)
        layer_count = len(past_by_request[0])
        padded_layers = []
        for layer_idx in range(layer_count):
            keys = []
            values = []
            for past in past_by_request:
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
            self._write_new_kv(
                item, self._as_legacy_past(outputs.past_key_values), len(item.token_ids)
            )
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
            past_key_values = tuple(
                (
                    torch.cat([past[layer_idx][0] for past in past_by_request], dim=0),
                    torch.cat([past[layer_idx][1] for past in past_by_request], dim=0),
                )
                for layer_idx in range(self.cache.config.num_layers)
            )
        input_ids = torch.tensor(
            [item.token_ids for item in batch], device=self.model.device, dtype=torch.long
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

    @staticmethod
    def _as_legacy_past(past_key_values: Any) -> Tuple[Tuple[torch.Tensor, torch.Tensor], ...]:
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

    def release(self, request_id: str) -> None:
        """Drop model-side past state for a terminal request."""

        del request_id

    def _past_batch_from_cache(
        self, batch: Tuple[ModelBatchItem, ...]
    ) -> List[Tuple[Tuple[torch.Tensor, torch.Tensor], ...] | None]:
        """Reconstruct model past states from authoritative paged storage."""

        lengths = tuple(item.sequence_length for item in batch)
        if not batch or max(lengths, default=0) == 0:
            return [None for _ in batch]
        sequence_ids = tuple(item.request_id for item in batch)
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


@dataclass
class _Request:
    """Mutable state owned by ``PrefillDecodeScheduler``."""

    request_id: str
    prompt_tokens: Tuple[int, ...]
    max_new_tokens: int
    eos_token_id: Optional[int]
    enqueued_at: float
    sampler: Optional[Sampler] = None
    phase: RequestPhase = RequestPhase.WAITING
    prefill_position: int = 0
    generated_tokens: List[int] = field(default_factory=list)
    started_at: Optional[float] = None
    first_token_at: Optional[float] = None
    completed_at: Optional[float] = None
    token_timestamps: List[float] = field(default_factory=list)


@dataclass(frozen=True)
class EngineStepResult:
    """Summary of one integrated scheduler step."""

    admitted: Tuple[str, ...]
    prefilled_tokens: int
    decoded_tokens: int
    completed: Tuple[str, ...]
    running: Tuple[str, ...]


class PrefillDecodeScheduler:
    """Coordinate request phases, real KV capacity, and backend execution."""

    def __init__(
        self,
        cache: PagedKVCache,
        max_batch_size: int,
        prefill_budget_tokens: int = 512,
    ) -> None:
        if max_batch_size <= 0:
            raise ValueError("max_batch_size must be positive")
        if prefill_budget_tokens <= 0:
            raise ValueError("prefill_budget_tokens must be positive")
        self.cache = cache
        self.max_batch_size = max_batch_size
        self.prefill_budget_tokens = prefill_budget_tokens
        self._waiting: List[_Request] = []
        self._running: Dict[str, _Request] = {}
        self._terminal: Dict[str, _Request] = {}
        self._next_request_number = 0
        self._step_count = 0
        self._batch_slots = 0
        self._batch_slot_capacity = 0
        self._backend: Optional[InferenceBackend] = None

    def submit(
        self,
        prompt_tokens: Tuple[int, ...],
        max_new_tokens: int,
        request_id: Optional[str] = None,
        eos_token_id: Optional[int] = None,
        enqueued_at: Optional[float] = None,
        sampler: Optional[Sampler] = None,
    ) -> str:
        """Queue an inference request without allocating cache blocks yet.

        ``enqueued_at`` is intended for controlled benchmarks and replay tests.
        Production callers should leave it unset so the scheduler records the
        current monotonic time.
        """

        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")
        prompt = tuple(prompt_tokens)
        if not prompt:
            raise ValueError("prompt_tokens must not be empty")
        if any(not isinstance(token, int) for token in prompt):
            raise TypeError("prompt_tokens must contain only integers")
        resolved_id = request_id or self._new_request_id()
        if not resolved_id or resolved_id in self._all_ids():
            raise ValueError(f"Request ID is invalid or already exists: {resolved_id}")
        self._waiting.append(
            _Request(
                request_id=resolved_id,
                prompt_tokens=prompt,
                max_new_tokens=max_new_tokens,
                eos_token_id=eos_token_id,
                enqueued_at=perf_counter() if enqueued_at is None else enqueued_at,
                sampler=sampler,
            )
        )
        return resolved_id

    @property
    def waiting_count(self) -> int:
        """Return the number of requests waiting for KV capacity or a slot."""

        return len(self._waiting)

    @property
    def running_count(self) -> int:
        """Return the number of requests currently in prefill or decode."""

        return len(self._running)

    def step(self, backend: InferenceBackend) -> EngineStepResult:
        """Run bounded prefill and decode work, then retire completed requests."""

        self._backend = backend
        self._step_count += 1
        admitted = self._admit_requests()
        prefilled_tokens = self._run_prefill(backend)
        completed = self._run_decode(backend)
        self._batch_slots += len(self._running)
        self._batch_slot_capacity += self.max_batch_size
        return EngineStepResult(
            admitted=tuple(admitted),
            prefilled_tokens=prefilled_tokens,
            decoded_tokens=self._last_decode_count,
            completed=tuple(completed),
            running=tuple(self._running),
        )

    def cancel(self, request_id: str) -> None:
        """Cancel a waiting or running request and release its KV blocks."""

        request = self._find_request(request_id)
        if request.phase in {
            RequestPhase.COMPLETED,
            RequestPhase.CANCELLED,
            RequestPhase.FAILED,
        }:
            raise ValueError(f"Request is already terminal: {request_id}")
        if request.phase is RequestPhase.WAITING:
            self._waiting.remove(request)
        else:
            self._running.pop(request_id, None)
            self.cache.release_sequence(request_id)
        request.phase = RequestPhase.CANCELLED
        self._terminal[request_id] = request
        self._release_backend_state(request_id)

    def get_request(self, request_id: str) -> Mapping[str, object]:
        """Return a serializable request snapshot for metrics or debugging."""

        request = self._find_request(request_id)
        return {
            "request_id": request.request_id,
            "phase": request.phase.value,
            "prompt_tokens": request.prompt_tokens,
            "generated_tokens": tuple(request.generated_tokens),
            "prefill_position": request.prefill_position,
            "block_table": (
                self.cache.get_block_table(request_id)
                if request.phase in {RequestPhase.PREFILL, RequestPhase.DECODE}
                else ()
            ),
        }

    def metrics(self) -> Mapping[str, float]:
        """Return scheduler latency, throughput, utilization, and cache metrics."""

        events = self.event_records()
        ttft = [event["ttft_ms"] for event in events if event["ttft_ms"] is not None]
        queue_times = [event["queue_ms"] for event in events if event["queue_ms"] is not None]
        inter_token = [latency for event in events for latency in event["inter_token_ms"]]
        terminal = list(self._terminal.values())
        generated = sum(len(request.generated_tokens) for request in terminal)
        return {
            "completed_requests": float(len(terminal)),
            "generated_tokens": float(generated),
            "median_ttft_ms": median(ttft) if ttft else 0.0,
            "p50_ttft_ms": self._percentile(ttft, 0.50),
            "p95_ttft_ms": self._percentile(ttft, 0.95),
            "p99_ttft_ms": self._percentile(ttft, 0.99),
            "median_queue_ms": median(queue_times) if queue_times else 0.0,
            "p50_inter_token_ms": self._percentile(inter_token, 0.50),
            "p95_inter_token_ms": self._percentile(inter_token, 0.95),
            "p99_inter_token_ms": self._percentile(inter_token, 0.99),
            "batch_utilization": self._batch_utilization(),
            "allocated_kv_blocks": float(self.cache.allocated_blocks),
            "free_kv_blocks": float(self.cache.free_blocks),
            "logical_kv_tokens": float(self.cache.logical_tokens),
            "reserved_kv_tokens": float(self.cache.reserved_tokens),
            "kv_padding_tokens": float(self.cache.padding_tokens),
        }

    def event_records(self) -> List[Dict[str, object]]:
        """Return one complete timing record for every terminal request."""

        records: List[Dict[str, object]] = []
        for request in self._terminal.values():
            timestamps = request.token_timestamps
            records.append(
                {
                    "request_id": request.request_id,
                    "status": request.phase.value,
                    "generated_tokens": len(request.generated_tokens),
                    "queue_ms": self._elapsed_ms(request.enqueued_at, request.started_at),
                    "ttft_ms": self._elapsed_ms(request.enqueued_at, request.first_token_at),
                    "total_ms": self._elapsed_ms(request.enqueued_at, request.completed_at),
                    "inter_token_ms": [
                        (current - previous) * 1000
                        for previous, current in zip(timestamps, timestamps[1:])
                    ],
                }
            )
        return records

    def _admit_requests(self) -> List[str]:
        admitted: List[str] = []
        remaining: List[_Request] = []
        for request in self._waiting:
            if len(self._running) >= self.max_batch_size:
                remaining.append(request)
                continue
            try:
                self.cache.allocate_sequence(
                    request.request_id,
                    0,
                    reserved_tokens=len(request.prompt_tokens) + request.max_new_tokens,
                )
            except CacheCapacityError:
                remaining.append(request)
                continue
            request.phase = RequestPhase.PREFILL
            request.started_at = perf_counter()
            self._running[request.request_id] = request
            admitted.append(request.request_id)
        self._waiting = remaining
        return admitted

    def _run_prefill(self, backend: InferenceBackend) -> int:
        budget = self.prefill_budget_tokens
        batch: List[ModelBatchItem] = []
        chunks: Dict[str, int] = {}
        for request in self._running.values():
            if request.phase is not RequestPhase.PREFILL or budget <= 0:
                continue
            chunk_size = min(len(request.prompt_tokens) - request.prefill_position, budget)
            if chunk_size == 0:
                request.phase = RequestPhase.DECODE
                continue
            start = request.prefill_position
            chunks[request.request_id] = chunk_size
            self.cache.append_tokens(request.request_id, chunk_size)
            batch.append(
                self._batch_item(request, request.prompt_tokens[start : start + chunk_size])
            )
            budget -= chunk_size
        if batch:
            try:
                backend.prefill(tuple(batch))
            except Exception:
                self._fail_requests(item.request_id for item in batch)
                raise
        processed = 0
        for request_id, chunk_size in chunks.items():
            request = self._running.get(request_id)
            if request is None:
                continue
            request.prefill_position += chunk_size
            processed += chunk_size
            if request.prefill_position == len(request.prompt_tokens):
                request.phase = RequestPhase.DECODE
        return processed

    def _run_decode(self, backend: InferenceBackend) -> List[str]:
        self._last_decode_count = 0
        batch = tuple(
            self._batch_item(
                request,
                (
                    (
                        request.generated_tokens[-1]
                        if request.generated_tokens
                        else request.prompt_tokens[-1]
                    ),
                ),
            )
            for request in self._running.values()
            if request.phase is RequestPhase.DECODE and self.cache.can_append(request.request_id, 1)
        )
        self._last_decode_count = len(batch)
        if not batch:
            return []
        for item in batch:
            self.cache.append_tokens(item.request_id, 1)
        try:
            next_tokens = backend.decode(batch)
            self._validate_decode_output(batch, next_tokens)
        except Exception:
            self._fail_requests(item.request_id for item in batch)
            raise

        completed: List[str] = []
        now = perf_counter()
        for item in batch:
            request = self._running[item.request_id]
            token = next_tokens[item.request_id]
            request.generated_tokens.append(token)
            request.token_timestamps.append(now)
            if request.first_token_at is None:
                request.first_token_at = now
            if (
                token == request.eos_token_id
                or len(request.generated_tokens) >= request.max_new_tokens
            ):
                request.phase = RequestPhase.COMPLETED
                request.completed_at = now
                self._terminal[request.request_id] = request
                del self._running[request.request_id]
                self.cache.release_sequence(request.request_id)
                self._release_backend_state(request.request_id)
                completed.append(request.request_id)
        return completed

    def _fail_requests(self, request_ids) -> None:
        for request_id in tuple(request_ids):
            request = self._running.pop(request_id, None)
            if request is None:
                continue
            request.phase = RequestPhase.FAILED
            self._terminal[request_id] = request
            self.cache.release_sequence(request_id)
            self._release_backend_state(request_id)

    def _release_backend_state(self, request_id: str) -> None:
        release = getattr(self._backend, "release", None)
        if release is not None:
            release(request_id)

    def _batch_item(self, request: _Request, token_ids: Tuple[int, ...]) -> ModelBatchItem:
        return ModelBatchItem(
            request_id=request.request_id,
            token_ids=tuple(token_ids),
            block_table=self.cache.get_block_table(request.request_id),
            sequence_length=request.prefill_position + len(request.generated_tokens),
            sampler=request.sampler,
        )

    def _find_request(self, request_id: str) -> _Request:
        for request in (
            *self._waiting,
            *self._running.values(),
            *self._terminal.values(),
        ):
            if request.request_id == request_id:
                return request
        raise KeyError(f"Unknown request: {request_id}")

    def _all_ids(self) -> set[str]:
        return {
            request.request_id
            for request in (
                *self._waiting,
                *self._running.values(),
                *self._terminal.values(),
            )
        }

    def _new_request_id(self) -> str:
        request_id = f"request-{self._next_request_number}"
        self._next_request_number += 1
        return request_id

    @staticmethod
    def _validate_decode_output(
        batch: Tuple[ModelBatchItem, ...], next_tokens: Mapping[str, int]
    ) -> None:
        expected = {item.request_id for item in batch}
        if set(next_tokens) != expected:
            raise ValueError("decode backend must return exactly one token per request")
        if any(not isinstance(next_tokens[request_id], int) for request_id in expected):
            raise TypeError("decode backend tokens must be integers")

    def _batch_utilization(self) -> float:
        if self._batch_slot_capacity == 0:
            return 0.0
        return self._batch_slots / self._batch_slot_capacity

    @staticmethod
    def _elapsed_ms(start: float, end: Optional[float]) -> Optional[float]:
        return (end - start) * 1000 if end is not None else None

    @staticmethod
    def _percentile(values: List[float], percentile: float) -> float:
        if not values:
            return 0.0
        values = sorted(values)
        index = min(int(percentile * len(values)), len(values) - 1)
        return values[index]

"""Request lifecycle scheduling for prefill and decode."""

from dataclasses import dataclass, field
from statistics import median
from time import perf_counter
from typing import Dict, List, Mapping, Optional, Tuple, cast

from ..cache import CacheCapacityError, PagedKVCache
from ..sampling import Sampler
from .types import InferenceBackend, ModelBatchItem, RequestPhase, SpeculativeDecodeResult


@dataclass
class _Request:
    """Mutable state owned by ``PrefillDecodeScheduler``."""

    request_id: str
    prompt_tokens: Tuple[int, ...]
    max_new_tokens: int
    eos_token_id: Optional[int]
    namespace: str
    enqueued_at: float
    sampler: Optional[Sampler] = None
    phase: RequestPhase = RequestPhase.WAITING
    prefill_position: int = 0
    generated_tokens: List[int] = field(default_factory=list)
    started_at: Optional[float] = None
    first_token_at: Optional[float] = None
    completed_at: Optional[float] = None
    token_timestamps: List[float] = field(default_factory=list)
    prefill_wait_steps: int = 0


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
        speculative_tokens: int = 0,
        prefill_policy: str = "insertion",
        prefill_chunk_size: int = 32,
        adaptive_short_threshold: Optional[int] = None,
        adaptive_slo_wait_steps: int = 1,
        adaptive_slo_max_concurrency: int = 16,
        max_retained_model_past_bytes: Optional[int] = None,
        retained_model_past_reservation_policy: str = "worst_case",
    ) -> None:
        if max_batch_size <= 0:
            raise ValueError("max_batch_size must be positive")
        if prefill_budget_tokens <= 0:
            raise ValueError("prefill_budget_tokens must be positive")
        if speculative_tokens < 0:
            raise ValueError("speculative_tokens must be non-negative")
        if prefill_policy not in {"fair", "insertion", "adaptive", "slo_adaptive"}:
            raise ValueError(
                "prefill_policy must be 'fair', 'insertion', 'adaptive', or 'slo_adaptive'"
            )
        if prefill_chunk_size <= 0:
            raise ValueError("prefill_chunk_size must be positive")
        if adaptive_short_threshold is not None and adaptive_short_threshold <= 0:
            raise ValueError("adaptive_short_threshold must be positive when provided")
        if adaptive_slo_wait_steps < 0:
            raise ValueError("adaptive_slo_wait_steps must be non-negative")
        if adaptive_slo_max_concurrency <= 0:
            raise ValueError("adaptive_slo_max_concurrency must be positive")
        if max_retained_model_past_bytes is not None and max_retained_model_past_bytes <= 0:
            raise ValueError("max_retained_model_past_bytes must be positive when provided")
        if retained_model_past_reservation_policy not in {"worst_case", "incremental"}:
            raise ValueError(
                "retained_model_past_reservation_policy must be 'worst_case' or 'incremental'"
            )
        self.cache = cache
        self.max_batch_size = max_batch_size
        self.prefill_budget_tokens = prefill_budget_tokens
        self.speculative_tokens = speculative_tokens
        self.prefill_policy = prefill_policy
        self.prefill_chunk_size = prefill_chunk_size
        self.adaptive_short_threshold = adaptive_short_threshold
        self.adaptive_slo_wait_steps = adaptive_slo_wait_steps
        self.adaptive_slo_max_concurrency = adaptive_slo_max_concurrency
        self.max_retained_model_past_bytes = max_retained_model_past_bytes
        self.retained_model_past_reservation_policy = retained_model_past_reservation_policy
        self._waiting: List[_Request] = []
        self._running: Dict[str, _Request] = {}
        self._terminal: Dict[str, _Request] = {}
        self._next_request_number = 0
        self._step_count = 0
        self._batch_slots = 0
        self._batch_slot_capacity = 0
        self._backend: Optional[InferenceBackend] = None
        self._speculative_proposed = 0
        self._speculative_accepted = 0
        self._speculative_fallback = 0
        self._speculative_rollbacks = 0
        self._prefill_cursor: Optional[str] = None
        self._prefill_chunks = 0
        self._slo_isolation_steps = 0
        self._retained_model_past_reservations: Dict[str, int] = {}

    def submit(
        self,
        prompt_tokens: Tuple[int, ...],
        max_new_tokens: int,
        request_id: Optional[str] = None,
        eos_token_id: Optional[int] = None,
        enqueued_at: Optional[float] = None,
        sampler: Optional[Sampler] = None,
        namespace: str = "default",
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
        if not isinstance(namespace, str) or not namespace.strip():
            raise ValueError("namespace must be a non-empty string")
        namespace = namespace.strip()
        resolved_id = request_id or self._new_request_id()
        if not resolved_id or resolved_id in self._all_ids():
            raise ValueError(f"Request ID is invalid or already exists: {resolved_id}")
        self._waiting.append(
            _Request(
                request_id=resolved_id,
                prompt_tokens=prompt,
                max_new_tokens=max_new_tokens,
                eos_token_id=eos_token_id,
                namespace=namespace,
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
            "namespace": request.namespace,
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
        ttft = [
            value
            for event in events
            if (value := cast(Optional[float], event["ttft_ms"])) is not None
        ]
        queue_times = [
            value
            for event in events
            if (value := cast(Optional[float], event["queue_ms"])) is not None
        ]
        inter_token = [
            latency for event in events for latency in cast(List[float], event["inter_token_ms"])
        ]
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
            "prefix_entries": float(self.cache.prefix_entries),
            "prefix_blocks": float(self.cache.prefix_blocks),
            "prefix_lookups": float(self.cache.prefix_lookups),
            "prefix_hits": float(self.cache.prefix_hits),
            "prefix_misses": float(self.cache.prefix_misses),
            "prefix_hit_tokens": float(self.cache.prefix_hit_tokens),
            "prefix_hit_rate": self.cache.prefix_hit_rate,
            "prefix_evictions": float(self.cache.prefix_evictions),
            "speculative_proposed_tokens": float(self._speculative_proposed),
            "speculative_accepted_tokens": float(self._speculative_accepted),
            "speculative_fallback_tokens": float(self._speculative_fallback),
            "speculative_rollbacks": float(self._speculative_rollbacks),
            "speculative_acceptance_rate": (
                self._speculative_accepted / self._speculative_proposed
                if self._speculative_proposed
                else 0.0
            ),
            "prefill_chunks": float(self._prefill_chunks),
            "slo_isolation_steps": float(self._slo_isolation_steps),
            "p95_prefill_wait_steps": self._percentile(
                [float(request.prefill_wait_steps) for request in terminal], 0.95
            ),
            "retained_model_past_budget_bytes": float(self.max_retained_model_past_bytes or 0),
            "reserved_retained_model_past_bytes": float(
                sum(self._retained_model_past_reservations.values())
            ),
            "retained_model_past_budget_utilization": (
                sum(self._retained_model_past_reservations.values())
                / self.max_retained_model_past_bytes
                if self.max_retained_model_past_bytes
                else 0.0
            ),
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
                    "prefill_wait_steps": request.prefill_wait_steps,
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
            retained_reservation = self._retained_model_past_reservation(
                request, for_admission=True
            )
            if (
                self.max_retained_model_past_bytes is not None
                and self.retained_model_past_reservation_policy == "incremental"
                and self._full_retained_model_past_reservation(request)
                > self.max_retained_model_past_bytes
            ):
                remaining.append(request)
                continue
            if (
                self.max_retained_model_past_bytes is not None
                and sum(self._retained_model_past_reservations.values()) + retained_reservation
                > self.max_retained_model_past_bytes
            ):
                remaining.append(request)
                continue
            try:
                prefix_length = self.cache.match_prefix(request.prompt_tokens, request.namespace)
                self.cache.allocate_sequence(
                    request.request_id,
                    prefix_length,
                    reserved_tokens=len(request.prompt_tokens) + request.max_new_tokens,
                    prefix_tokens=request.prompt_tokens,
                    namespace=request.namespace,
                )
            except CacheCapacityError:
                remaining.append(request)
                continue
            request.phase = RequestPhase.PREFILL
            request.prefill_position = prefix_length
            request.started_at = perf_counter()
            self._running[request.request_id] = request
            if retained_reservation:
                self._retained_model_past_reservations[request.request_id] = retained_reservation
            admitted.append(request.request_id)
            if request.prefill_position == len(request.prompt_tokens):
                request.phase = RequestPhase.DECODE
        self._waiting = remaining
        return admitted

    def _run_prefill(self, backend: InferenceBackend) -> int:
        budget = self.prefill_budget_tokens
        batch: List[ModelBatchItem] = []
        chunks: Dict[str, int] = {}
        candidates = [
            request for request in self._running.values() if request.phase is RequestPhase.PREFILL
        ]
        if self.prefill_policy == "insertion":
            ordered = candidates
            for request in ordered:
                if budget <= 0:
                    break
                chunk_size = min(len(request.prompt_tokens) - request.prefill_position, budget)
                if chunk_size == 0:
                    request.phase = RequestPhase.DECODE
                    continue
                chunks[request.request_id] = chunk_size
                self.cache.append_tokens(request.request_id, chunk_size)
                budget -= chunk_size
                self._prefill_chunks += 1
        elif self.prefill_policy == "fair":
            ordered = self._rotate_prefill_candidates(candidates)
            allocated: Dict[str, int] = {}
            last_request_id: Optional[str] = None
            while budget > 0 and ordered:
                made_progress = False
                for request in ordered:
                    remaining = (
                        len(request.prompt_tokens)
                        - request.prefill_position
                        - allocated.get(request.request_id, 0)
                    )
                    if remaining <= 0 or budget <= 0:
                        continue
                    chunk_size = min(self.prefill_chunk_size, remaining, budget)
                    allocated[request.request_id] = (
                        allocated.get(request.request_id, 0) + chunk_size
                    )
                    self.cache.append_tokens(request.request_id, chunk_size)
                    budget -= chunk_size
                    self._prefill_chunks += 1
                    last_request_id = request.request_id
                    made_progress = True
                if not made_progress:
                    break
            chunks.update(allocated)
            if last_request_id is not None:
                candidate_ids = [request.request_id for request in candidates]
                next_index = (candidate_ids.index(last_request_id) + 1) % len(candidate_ids)
                self._prefill_cursor = candidate_ids[next_index]
        else:
            threshold = self.adaptive_short_threshold or self.prefill_chunk_size
            short_candidates = [
                request
                for request in candidates
                if len(request.prompt_tokens) - request.prefill_position <= threshold
            ]
            isolate_short = bool(short_candidates)
            if self.prefill_policy == "slo_adaptive":
                isolate_short = bool(short_candidates) and (
                    len(candidates) <= self.adaptive_slo_max_concurrency
                    or any(
                        request.prefill_wait_steps >= self.adaptive_slo_wait_steps
                        for request in short_candidates
                    )
                )
                if isolate_short:
                    self._slo_isolation_steps += 1
            if isolate_short:
                for request in short_candidates:
                    if budget <= 0:
                        break
                    remaining = len(request.prompt_tokens) - request.prefill_position
                    chunk_size = min(remaining, budget)
                    chunks[request.request_id] = chunk_size
                    self.cache.append_tokens(request.request_id, chunk_size)
                    budget -= chunk_size
                    self._prefill_chunks += 1
            else:
                for request in candidates:
                    if budget <= 0:
                        break
                    chunk_size = min(len(request.prompt_tokens) - request.prefill_position, budget)
                    if chunk_size == 0:
                        request.phase = RequestPhase.DECODE
                        continue
                    chunks[request.request_id] = chunk_size
                    self.cache.append_tokens(request.request_id, chunk_size)
                    budget -= chunk_size
                    self._prefill_chunks += 1

        selected_ids = set(chunks)
        for request in candidates:
            if request.request_id not in selected_ids:
                request.prefill_wait_steps += 1
        for request in candidates:
            chunk_size = chunks.get(request.request_id, 0)
            if chunk_size == 0:
                continue
            start = request.prefill_position
            batch.append(
                self._batch_item(request, request.prompt_tokens[start : start + chunk_size])
            )
        if batch:
            try:
                backend.prefill(tuple(batch))
            except Exception:
                self._fail_requests(item.request_id for item in batch)
                raise
        processed = 0
        for request_id, chunk_size in chunks.items():
            current_request = self._running.get(request_id)
            if current_request is None:
                continue
            current_request.prefill_position += chunk_size
            processed += chunk_size
            if current_request.prefill_position == len(current_request.prompt_tokens):
                current_request.phase = RequestPhase.DECODE
                self.cache.register_prefix(
                    current_request.request_id,
                    current_request.prompt_tokens,
                    current_request.namespace,
                )
        return processed

    def _rotate_prefill_candidates(self, candidates: List[_Request]) -> List[_Request]:
        """Return prefill candidates beginning at the fair scheduling cursor."""

        if not candidates:
            return []
        ids = [request.request_id for request in candidates]
        start = ids.index(self._prefill_cursor) if self._prefill_cursor in ids else 0
        return candidates[start:] + candidates[:start]

    def _run_decode(self, backend: InferenceBackend) -> List[str]:
        self._last_decode_count = 0
        candidates = [
            request
            for request in self._running.values()
            if request.phase is RequestPhase.DECODE and self.cache.can_append(request.request_id, 1)
        ]
        growth: Dict[str, int] = {}
        reserved = sum(self._retained_model_past_reservations.values())
        for request in candidates:
            required = self._retained_model_past_reservation(request, for_admission=False)
            increase = max(
                0, required - self._retained_model_past_reservations.get(request.request_id, 0)
            )
            if (
                self.max_retained_model_past_bytes is not None
                and reserved + increase > self.max_retained_model_past_bytes
            ):
                continue
            growth[request.request_id] = increase
            reserved += increase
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
            for request in candidates
            if request.request_id in growth
        )
        if (
            not batch
            and candidates
            and self.retained_model_past_reservation_policy == "incremental"
        ):
            for request in candidates[1:]:
                self._evict_retained_model_past(request.request_id)
            first = candidates[0]
            required = self._retained_model_past_reservation(first, for_admission=False)
            increase = max(
                0, required - self._retained_model_past_reservations.get(first.request_id, 0)
            )
            if (
                self.max_retained_model_past_bytes is None
                or sum(self._retained_model_past_reservations.values()) + increase
                <= self.max_retained_model_past_bytes
            ):
                growth = {first.request_id: increase}
                token = (
                    first.generated_tokens[-1]
                    if first.generated_tokens
                    else first.prompt_tokens[-1]
                )
                batch = (self._batch_item(first, (token,)),)
        self._last_decode_count = len(batch)
        if not batch:
            return []
        speculative_decode = getattr(backend, "decode_speculative", None)
        commit_speculative = getattr(backend, "commit_speculative", None)
        if (
            self.speculative_tokens > 0
            and getattr(backend, "speculative_available", False)
            and speculative_decode is not None
            and commit_speculative is not None
        ):
            return self._run_speculative_decode(
                backend, batch, speculative_decode, commit_speculative
            )
        try:
            for item in batch:
                self._grow_retained_model_past_reservation(item.request_id, growth[item.request_id])
                self.cache.append_tokens(item.request_id, 1)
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

    def _run_speculative_decode(
        self,
        backend: InferenceBackend,
        batch: Tuple[ModelBatchItem, ...],
        decode_speculative,
        commit_speculative,
    ) -> List[str]:
        """Run a backend speculation round with transactional KV commits."""

        try:
            results = decode_speculative(batch, self.speculative_tokens)
            expected = {item.request_id for item in batch}
            if set(results) != expected:
                raise ValueError("speculative backend must return exactly one result per request")
            normalized: Dict[str, SpeculativeDecodeResult] = {}
            for item in batch:
                result = results[item.request_id]
                if not isinstance(result, SpeculativeDecodeResult):
                    raise TypeError(
                        "speculative backend must return SpeculativeDecodeResult values"
                    )
                if not result.tokens or len(result.tokens) > item.remaining_tokens:
                    raise ValueError("speculative backend returned an invalid token window")
                if result.proposed_tokens < result.accepted_tokens:
                    raise ValueError("accepted speculative tokens exceed proposals")
                tokens = result.tokens
                if item.eos_token_id is not None and item.eos_token_id in tokens:
                    tokens = tokens[: tokens.index(item.eos_token_id) + 1]
                normalized[item.request_id] = SpeculativeDecodeResult(
                    tokens=tokens,
                    proposed_tokens=result.proposed_tokens,
                    accepted_tokens=result.accepted_tokens,
                    fallback_tokens=result.fallback_tokens,
                )
            for item in batch:
                result = normalized[item.request_id]
                self.cache.append_tokens(item.request_id, len(result.tokens))
                commit_speculative(item, result.tokens)
                self._speculative_proposed += result.proposed_tokens
                self._speculative_accepted += result.accepted_tokens
                self._speculative_fallback += result.fallback_tokens
                if result.accepted_tokens < result.proposed_tokens:
                    self._speculative_rollbacks += 1
        except Exception:
            self._fail_requests(item.request_id for item in batch)
            raise

        completed: List[str] = []
        now = perf_counter()
        self._last_decode_count = 0
        for item in batch:
            request = self._running[item.request_id]
            result = normalized[item.request_id]
            request.generated_tokens.extend(result.tokens)
            self._last_decode_count += len(result.tokens)
            request.token_timestamps.extend([now] * len(result.tokens))
            if request.first_token_at is None:
                request.first_token_at = now
            if (
                request.generated_tokens[-1] == request.eos_token_id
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
        self._retained_model_past_reservations.pop(request_id, None)
        release = getattr(self._backend, "release", None)
        if release is not None:
            release(request_id)

    def _retained_model_past_reservation(self, request: _Request, for_admission: bool) -> int:
        """Return a worst-case model KV reservation for an admitted request."""

        if self.max_retained_model_past_bytes is None:
            return 0
        if not getattr(self._backend, "retains_model_past", False):
            return 0
        estimate = getattr(self._backend, "retained_model_past_bytes_for_tokens", None)
        if estimate is None:
            raise TypeError(
                "backend must estimate retained model past when its budget is configured"
            )
        if self.retained_model_past_reservation_policy == "incremental":
            evict = getattr(self._backend, "evict_model_past", None)
            if evict is None:
                raise TypeError(
                    "incremental retained model past requires live mirror eviction support"
                )
        if getattr(self._backend, "preallocates_retained_model_past", False):
            token_count = len(request.prompt_tokens) + request.max_new_tokens
        elif self._uses_worst_case_retained_reservation():
            token_count = len(request.prompt_tokens) + request.max_new_tokens
        elif for_admission:
            token_count = len(request.prompt_tokens) + 1
        else:
            token_count = len(request.prompt_tokens) + len(request.generated_tokens) + 1
        reservation = estimate(token_count)
        if not isinstance(reservation, int) or reservation < 0:
            raise TypeError("backend retained model past estimate must be a non-negative integer")
        return reservation

    def _full_retained_model_past_reservation(self, request: _Request) -> int:
        """Return the full request reservation used to prove incremental progress."""

        if self.max_retained_model_past_bytes is None:
            return 0
        if not getattr(self._backend, "retains_model_past", False):
            return 0
        estimate = getattr(self._backend, "retained_model_past_bytes_for_tokens", None)
        if estimate is None:
            raise TypeError(
                "backend must estimate retained model past when its budget is configured"
            )
        return estimate(len(request.prompt_tokens) + request.max_new_tokens)

    def _uses_worst_case_retained_reservation(self) -> bool:
        """Return whether the current backend requires a full-output reservation."""

        if self.retained_model_past_reservation_policy == "worst_case":
            return True
        return self.speculative_tokens > 0 and bool(
            getattr(self._backend, "speculative_available", False)
        )

    def _grow_retained_model_past_reservation(self, request_id: str, increase: int) -> None:
        """Grow a live request's retained-past reservation before model execution."""

        if increase:
            self._retained_model_past_reservations[request_id] = (
                self._retained_model_past_reservations.get(request_id, 0) + increase
            )

    def _evict_retained_model_past(self, request_id: str) -> None:
        """Evict a live mirror while preserving the request's paged KV state."""

        evict = getattr(self._backend, "evict_model_past", None)
        if evict is None:
            raise TypeError("backend must support retained model past eviction")
        evict(request_id)
        self._retained_model_past_reservations.pop(request_id, None)

    def _batch_item(self, request: _Request, token_ids: Tuple[int, ...]) -> ModelBatchItem:
        return ModelBatchItem(
            request_id=request.request_id,
            token_ids=tuple(token_ids),
            block_table=self.cache.get_block_table(request.request_id),
            sequence_length=request.prefill_position + len(request.generated_tokens),
            sampler=request.sampler,
            context_tokens=request.prompt_tokens + tuple(request.generated_tokens),
            remaining_tokens=request.max_new_tokens - len(request.generated_tokens),
            eos_token_id=request.eos_token_id,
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

"""Continuous batching scheduler for model-agnostic token generation."""

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Deque, Dict, List, Mapping, Optional, Tuple


class SequenceStatus(str, Enum):
    """Lifecycle states for a scheduled sequence."""

    WAITING = "waiting"
    RUNNING = "running"
    COMPLETED = "completed"


@dataclass
class SequenceState:
    """Mutable scheduler state for one request."""

    request_id: str
    prompt_tokens: Tuple[int, ...]
    max_new_tokens: int
    eos_token_id: Optional[int]
    generated_tokens: List[int] = field(default_factory=list)
    status: SequenceStatus = SequenceStatus.WAITING


@dataclass(frozen=True)
class SequenceSnapshot:
    """Read-only sequence view supplied to a model step callback."""

    request_id: str
    prompt_tokens: Tuple[int, ...]
    generated_tokens: Tuple[int, ...]
    max_new_tokens: int
    eos_token_id: Optional[int]
    status: SequenceStatus


@dataclass(frozen=True)
class SchedulerStepResult:
    """Observable result of one scheduler iteration."""

    admitted: Tuple[str, ...]
    completed: Tuple[str, ...]
    running: Tuple[str, ...]
    batch_size: int
    produced_tokens: int


BatchStep = Callable[[Tuple[SequenceSnapshot, ...]], Mapping[str, int]]


class ContinuousBatchScheduler:
    """Admit, execute, and retire requests independently on every step.

    The scheduler does not know how a model computes logits. The caller supplies
    a batched callback that returns one token per snapshot. This keeps admission
    control testable independently from model attention and HTTP serving.
    """

    def __init__(self, max_batch_size: int) -> None:
        if not isinstance(max_batch_size, int) or max_batch_size <= 0:
            raise ValueError("max_batch_size must be a positive integer")
        self.max_batch_size = max_batch_size
        self._waiting: Deque[SequenceState] = deque()
        self._running: Dict[str, SequenceState] = {}
        self._completed: Dict[str, SequenceState] = {}
        self._next_request_number = 0

    @property
    def waiting_count(self) -> int:
        """Return the number of requests waiting for a batch slot."""

        return len(self._waiting)

    @property
    def running_count(self) -> int:
        """Return the number of requests in the active batch."""

        return len(self._running)

    @property
    def completed_count(self) -> int:
        """Return the number of terminal requests retained by the scheduler."""

        return len(self._completed)

    def submit(
        self,
        prompt_tokens: Tuple[int, ...],
        max_new_tokens: int,
        request_id: Optional[str] = None,
        eos_token_id: Optional[int] = None,
    ) -> str:
        """Queue a request and return its stable identifier."""

        if not isinstance(max_new_tokens, int) or max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be a positive integer")
        normalized_prompt = tuple(prompt_tokens)
        if any(not isinstance(token, int) for token in normalized_prompt):
            raise TypeError("prompt_tokens must contain only integers")
        if eos_token_id is not None and not isinstance(eos_token_id, int):
            raise TypeError("eos_token_id must be an integer or None")

        resolved_id = request_id or self._new_request_id()
        if not resolved_id or not isinstance(resolved_id, str):
            raise ValueError("request_id must be a non-empty string")
        if self._contains_request(resolved_id):
            raise ValueError(f"Request already exists: {resolved_id}")

        self._waiting.append(
            SequenceState(
                request_id=resolved_id,
                prompt_tokens=normalized_prompt,
                max_new_tokens=max_new_tokens,
                eos_token_id=eos_token_id,
            )
        )
        return resolved_id

    def step(self, batch_step: BatchStep) -> SchedulerStepResult:
        """Run one batched decode step and refill slots after completions.

        If the callback raises or returns an incomplete batch, newly admitted
        requests are restored to the front of the waiting queue unchanged.
        """

        admitted_states = self._admit_waiting()
        batch = tuple(self._snapshot(state) for state in self._running.values())
        if not batch:
            return SchedulerStepResult(
                admitted=tuple(state.request_id for state in admitted_states),
                completed=(),
                running=(),
                batch_size=0,
                produced_tokens=0,
            )

        try:
            next_tokens = batch_step(batch)
            self._validate_batch_output(batch, next_tokens)
        except Exception:
            self._rollback_admission(admitted_states)
            raise

        completed: List[str] = []
        for snapshot in batch:
            state = self._running[snapshot.request_id]
            token = next_tokens[snapshot.request_id]
            state.generated_tokens.append(token)
            if self._is_complete(state, token):
                state.status = SequenceStatus.COMPLETED
                self._completed[state.request_id] = state
                del self._running[state.request_id]
                completed.append(state.request_id)

        refill_states = self._admit_waiting()
        admitted = tuple(
            state.request_id for state in (*admitted_states, *refill_states)
        )
        return SchedulerStepResult(
            admitted=admitted,
            completed=tuple(completed),
            running=tuple(self._running),
            batch_size=len(batch),
            produced_tokens=len(batch),
        )

    def get_sequence(self, request_id: str) -> SequenceSnapshot:
        """Return a read-only view of a queued, running, or completed request."""

        for state in (
            *self._waiting,
            *self._running.values(),
            *self._completed.values(),
        ):
            if state.request_id == request_id:
                return self._snapshot(state)
        raise KeyError(f"Unknown request: {request_id}")

    def pop_completed(self, request_id: str) -> SequenceSnapshot:
        """Remove and return a completed request's final token sequence."""

        state = self._completed.pop(request_id, None)
        if state is None:
            raise KeyError(f"Request is not completed: {request_id}")
        return self._snapshot(state)

    def _admit_waiting(self) -> List[SequenceState]:
        admitted: List[SequenceState] = []
        while self._waiting and len(self._running) < self.max_batch_size:
            state = self._waiting.popleft()
            state.status = SequenceStatus.RUNNING
            self._running[state.request_id] = state
            admitted.append(state)
        return admitted

    def _rollback_admission(self, admitted: List[SequenceState]) -> None:
        for state in admitted:
            self._running.pop(state.request_id, None)
            state.status = SequenceStatus.WAITING
        self._waiting.extendleft(reversed(admitted))

    def _validate_batch_output(
        self, batch: Tuple[SequenceSnapshot, ...], next_tokens: Mapping[str, int]
    ) -> None:
        expected = {snapshot.request_id for snapshot in batch}
        actual = set(next_tokens)
        if actual != expected:
            raise ValueError(
                f"batch callback returned IDs {sorted(actual)}, expected {sorted(expected)}"
            )
        if any(not isinstance(next_tokens[request_id], int) for request_id in expected):
            raise TypeError("batch callback must return an integer token per request")

    @staticmethod
    def _is_complete(state: SequenceState, token: int) -> bool:
        return (
            token == state.eos_token_id
            or len(state.generated_tokens) >= state.max_new_tokens
        )

    @staticmethod
    def _snapshot(state: SequenceState) -> SequenceSnapshot:
        return SequenceSnapshot(
            request_id=state.request_id,
            prompt_tokens=state.prompt_tokens,
            generated_tokens=tuple(state.generated_tokens),
            max_new_tokens=state.max_new_tokens,
            eos_token_id=state.eos_token_id,
            status=state.status,
        )

    def _contains_request(self, request_id: str) -> bool:
        return any(
            state.request_id == request_id
            for state in (
                *self._waiting,
                *self._running.values(),
                *self._completed.values(),
            )
        )

    def _new_request_id(self) -> str:
        request_id = f"request-{self._next_request_number}"
        self._next_request_number += 1
        return request_id

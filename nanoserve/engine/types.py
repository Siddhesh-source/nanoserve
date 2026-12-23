"""Shared contracts and request state for the inference engine."""

from dataclasses import dataclass
from enum import Enum
from typing import Mapping, Optional, Protocol, Tuple

from ..sampling import Sampler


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
    context_tokens: Tuple[int, ...] = ()
    remaining_tokens: int = 0
    eos_token_id: Optional[int] = None


@dataclass(frozen=True)
class SpeculativeDecodeResult:
    """Verified tokens and accounting returned by a speculative backend step."""

    tokens: Tuple[int, ...]
    proposed_tokens: int
    accepted_tokens: int
    fallback_tokens: int


class InferenceBackend(Protocol):
    """Backend contract required by the integrated scheduler."""

    def prefill(self, batch: Tuple[ModelBatchItem, ...]) -> None:
        """Process prompt chunks and update the backend's model state."""

    def decode(self, batch: Tuple[ModelBatchItem, ...]) -> Mapping[str, int]:
        """Return one next token for every decode item."""

    def release(self, request_id: str) -> None:
        """Release model-side state for a terminal request."""

    @property
    def retains_model_past(self) -> bool:
        """Return whether admitted requests retain a model-side KV mirror."""

    def retained_model_past_bytes_for_tokens(self, token_count: int) -> int:
        """Estimate retained model KV bytes for a sequence length."""

    def evict_model_past(self, request_id: str) -> None:
        """Drop a live request's retained mirror without ending the request."""

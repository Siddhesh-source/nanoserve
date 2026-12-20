"""Shared contracts and request state for the inference engine."""

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Mapping, Optional, Protocol, Tuple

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


class InferenceBackend(Protocol):
    """Backend contract required by the integrated scheduler."""

    def prefill(self, batch: Tuple[ModelBatchItem, ...]) -> None:
        """Process prompt chunks and update the backend's model state."""

    def decode(self, batch: Tuple[ModelBatchItem, ...]) -> Mapping[str, int]:
        """Return one next token for every decode item."""

    def release(self, request_id: str) -> None:
        """Release model-side state for a terminal request."""

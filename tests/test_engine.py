"""Integration tests for prefill/decode scheduling and KV ownership."""

import pytest
import torch
from types import SimpleNamespace

from nanoserve.cache import KVCacheConfig, PagedKVCache
from nanoserve.engine import HuggingFaceBackend, PrefillDecodeScheduler, RequestPhase


class FakeBackend:
    """Small backend that records batches and emits deterministic tokens."""

    def __init__(self) -> None:
        self.prefill_batches = []
        self.decode_batches = []

    def prefill(self, batch):
        self.prefill_batches.append(batch)

    def decode(self, batch):
        self.decode_batches.append(batch)
        return {item.request_id: 1 for item in batch}


class FakeCausalLM:
    """Minimal cache-producing model for the Hugging Face adapter contract."""

    def __call__(self, input_ids, attention_mask, past_key_values, use_cache):
        past_length = 0 if past_key_values is None else past_key_values[0][0].shape[2]
        total_length = past_length + input_ids.shape[1]
        key = torch.arange(total_length * 2, dtype=torch.float32).reshape(
            1, 1, total_length, 2
        )
        value = key + 100
        logits = torch.zeros((1, input_ids.shape[1], 4), dtype=torch.float32)
        logits[:, :, 2] = 1
        return SimpleNamespace(logits=logits, past_key_values=((key, value),))


class FakeModelWrapper:
    """Model wrapper shape consumed by ``HuggingFaceBackend``."""

    device = "cpu"

    def __init__(self) -> None:
        self.model = FakeCausalLM()


def make_scheduler(blocks: int = 16, budget: int = 3) -> PrefillDecodeScheduler:
    cache = PagedKVCache(KVCacheConfig(blocks, 4, 1, 1, 2))
    return PrefillDecodeScheduler(cache, max_batch_size=2, prefill_budget_tokens=budget)


def test_prefill_is_chunked_before_decode() -> None:
    scheduler = make_scheduler(budget=3)
    request_id = scheduler.submit((1, 2, 3, 4, 5), 2, request_id="request")
    backend = FakeBackend()

    first = scheduler.step(backend)
    second = scheduler.step(backend)
    third = scheduler.step(backend)

    assert first.prefilled_tokens == 3
    assert second.prefilled_tokens == 2
    assert second.decoded_tokens == 1
    assert third.decoded_tokens == 1
    assert backend.prefill_batches[0][0].token_ids == (1, 2, 3)
    assert scheduler.get_request(request_id)["phase"] == RequestPhase.COMPLETED.value


def test_completion_releases_reserved_kv_blocks() -> None:
    scheduler = make_scheduler()
    request_id = scheduler.submit((1,), 1, request_id="request")
    backend = FakeBackend()

    result = scheduler.step(backend)

    assert result.completed == (request_id,)
    assert scheduler.cache.allocated_blocks == 0
    assert scheduler.metrics()["completed_requests"] == 1


def test_capacity_blocks_admission_without_corrupting_waiting_queue() -> None:
    scheduler = make_scheduler(blocks=1)
    first = scheduler.submit((1, 2), 2, request_id="first")
    second = scheduler.submit((3, 4), 2, request_id="second")
    backend = FakeBackend()

    result = scheduler.step(backend)

    assert result.admitted == (first,)
    assert scheduler.get_request(second)["phase"] == RequestPhase.WAITING.value


def test_cancel_releases_running_request_cache() -> None:
    scheduler = make_scheduler()
    request_id = scheduler.submit((1, 2), 2, request_id="request")
    scheduler.step(FakeBackend())

    scheduler.cancel(request_id)

    assert scheduler.cache.allocated_blocks == 0
    assert scheduler.get_request(request_id)["phase"] == RequestPhase.CANCELLED.value


def test_decode_failure_releases_all_affected_requests() -> None:
    scheduler = make_scheduler()
    first = scheduler.submit((1,), 2, request_id="first")
    second = scheduler.submit((2,), 2, request_id="second")
    scheduler.step(FakeBackend())

    class FailingBackend(FakeBackend):
        def decode(self, batch):
            raise RuntimeError("backend failure")

    with pytest.raises(RuntimeError, match="backend failure"):
        scheduler.step(FailingBackend())

    assert scheduler.cache.allocated_blocks == 0
    assert scheduler.get_request(first)["phase"] == RequestPhase.FAILED.value
    assert scheduler.get_request(second)["phase"] == RequestPhase.FAILED.value


def test_hugging_face_backend_writes_kv_and_releases_past() -> None:
    cache = PagedKVCache(KVCacheConfig(4, 4, 1, 1, 2, dtype=torch.float32))
    scheduler = PrefillDecodeScheduler(cache, max_batch_size=1, prefill_budget_tokens=8)
    request_id = scheduler.submit((1, 2), 1, request_id="request")
    backend = HuggingFaceBackend(FakeModelWrapper(), cache)

    result = scheduler.step(backend)

    assert result.completed == (request_id,)
    assert cache.allocated_blocks == 0
    assert backend._past_key_values == {}

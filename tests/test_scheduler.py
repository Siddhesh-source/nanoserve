"""Tests for continuous batching admission and lifecycle behavior."""

import pytest

from nanoserve.scheduler import ContinuousBatchScheduler


def _next_token(batch):
    return {sequence.request_id: 1 for sequence in batch}


def test_admits_only_available_batch_slots() -> None:
    scheduler = ContinuousBatchScheduler(max_batch_size=2)
    first = scheduler.submit((1,), 2, request_id="first")
    second = scheduler.submit((2,), 2, request_id="second")
    third = scheduler.submit((3,), 2, request_id="third")

    result = scheduler.step(_next_token)

    assert result.admitted == (first, second)
    assert result.running == (first, second)
    assert scheduler.waiting_count == 1
    assert third not in result.running


def test_completed_sequence_is_replaced_without_stopping_batch() -> None:
    scheduler = ContinuousBatchScheduler(max_batch_size=2)
    first = scheduler.submit((1,), 2, request_id="first", eos_token_id=9)
    second = scheduler.submit((2,), 3, request_id="second")
    third = scheduler.submit((3,), 2, request_id="third")

    def callback(batch):
        return {
            sequence.request_id: 9 if sequence.request_id == first else 1
            for sequence in batch
        }

    result = scheduler.step(callback)

    assert result.completed == (first,)
    assert third in result.admitted
    assert result.running == (second, third)
    assert scheduler.get_sequence(third).status is not None


def test_max_new_tokens_completes_request() -> None:
    scheduler = ContinuousBatchScheduler(max_batch_size=1)
    request_id = scheduler.submit((1,), 2, request_id="request")

    scheduler.step(_next_token)
    result = scheduler.step(_next_token)

    assert result.completed == (request_id,)
    assert scheduler.pop_completed(request_id).generated_tokens == (1, 1)


def test_callback_failure_restores_admitted_requests() -> None:
    scheduler = ContinuousBatchScheduler(max_batch_size=2)
    scheduler.submit((1,), 2, request_id="first")
    scheduler.submit((2,), 2, request_id="second")
    scheduler.submit((3,), 2, request_id="third")

    def failing_callback(batch):
        raise RuntimeError("model step failed")

    with pytest.raises(RuntimeError, match="model step failed"):
        scheduler.step(failing_callback)

    assert scheduler.running_count == 0
    assert scheduler.waiting_count == 3
    assert scheduler.get_sequence("first").generated_tokens == ()


def test_callback_must_return_exact_batch_ids() -> None:
    scheduler = ContinuousBatchScheduler(max_batch_size=1)
    scheduler.submit((1,), 2, request_id="request")

    with pytest.raises(ValueError, match="expected"):
        scheduler.step(lambda batch: {})


def test_duplicate_and_invalid_requests_are_rejected() -> None:
    scheduler = ContinuousBatchScheduler(max_batch_size=1)
    scheduler.submit((1,), 2, request_id="request")

    with pytest.raises(ValueError, match="already exists"):
        scheduler.submit((2,), 2, request_id="request")
    with pytest.raises(ValueError, match="positive integer"):
        scheduler.submit((2,), 0)
    with pytest.raises(TypeError, match="only integers"):
        scheduler.submit(("token",), 2)  # type: ignore[arg-type]


def test_empty_scheduler_step_is_a_noop() -> None:
    scheduler = ContinuousBatchScheduler(max_batch_size=2)

    result = scheduler.step(_next_token)

    assert result.batch_size == 0
    assert result.produced_tokens == 0

"""Unit tests for deterministic quantized-serving stress workload planning."""

from benchmarks.quantization_serving_stress import _StageTimingBackend, _make_arrival_plan


def test_arrival_plan_covers_concurrency_four() -> None:
    """The first wave contains every request exactly once."""
    plan = _make_arrival_plan(4)

    assert plan == {0: [0, 1, 2, 3]}


def test_arrival_plan_covers_concurrency_sixteen_without_gaps() -> None:
    """Four waves cover all sixteen request IDs without duplicates."""
    plan = _make_arrival_plan(16)

    assert list(plan) == [0, 2, 4, 6]
    assert [request_id for wave in plan.values() for request_id in wave] == list(range(16))


def test_arrival_plan_truncates_partial_final_wave() -> None:
    """Unsupported intermediate sizes still receive contiguous request IDs."""
    plan = _make_arrival_plan(6)

    assert plan == {0: [0, 1, 2, 3], 2: [4, 5]}


def test_stage_timing_backend_delegates_without_synchronization() -> None:
    """Stage instrumentation preserves backend calls and token results."""

    class Backend:
        def __init__(self) -> None:
            self.prefilled = 0
            self.released = []

        def prefill(self, batch) -> None:
            self.prefilled += len(batch)

        def decode(self, batch):
            return {item: 1 for item in batch}

        def release(self, request_id: str) -> None:
            self.released.append(request_id)

    source = Backend()
    timed = _StageTimingBackend(source, synchronize=False)

    timed.prefill(("a", "b"))
    assert timed.decode(("a",)) == {"a": 1}
    timed.release("request-a")

    assert source.prefilled == 2
    assert source.released == ["request-a"]
    assert timed.prefill_ms >= 0
    assert timed.decode_ms >= 0

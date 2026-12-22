"""Unit tests for the optional vLLM comparison harness."""

import argparse

import pytest

from benchmarks.compare_vllm import _parse_ints, _prompts, run


def test_parse_ints_rejects_empty_and_non_positive_values() -> None:
    """Workload dimensions must be explicit positive integers."""
    assert _parse_ints("1, 4,16") == (1, 4, 16)
    with pytest.raises(ValueError):
        _parse_ints("1,0")
    with pytest.raises(ValueError):
        _parse_ints("")


def test_prompts_are_deterministic_and_repeat_for_large_concurrency() -> None:
    """The two backends receive the same deterministic prompt sequence."""
    first = _prompts(6)
    second = _prompts(6)

    assert first == second
    assert len(first) == 6
    assert first[0] == first[4]


def test_run_rejects_unknown_backend_before_spawning(tmp_path) -> None:
    """Invalid backend names fail before any subprocess is created."""
    args = argparse.Namespace(
        backends="nanoserve,unknown",
        output=tmp_path / "comparison",
        model="unused",
        concurrencies="1",
        max_new_tokens=1,
        warmups=0,
        repetitions=1,
        gpu_memory_utilization=0.8,
    )

    with pytest.raises(ValueError, match="only nanoserve and vllm"):
        run(args)

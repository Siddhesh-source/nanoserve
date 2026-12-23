"""Unit tests for the optional vLLM comparison harness."""

import argparse
import subprocess
from types import SimpleNamespace

import pytest

import benchmarks.compare_vllm as compare_vllm
from benchmarks.compare_vllm import _child_failure_detail, _parse_ints, _prompts, run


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


def test_run_preserves_full_child_traceback_for_remote_debugging(monkeypatch, tmp_path) -> None:
    """A failed isolated backend must expose its traceback, command, and streams."""
    args = argparse.Namespace(
        backends="nanoserve",
        output=tmp_path / "comparison",
        model="tiny-model",
        concurrencies="1",
        max_new_tokens=1,
        warmups=0,
        repetitions=1,
        gpu_memory_utilization=0.8,
    )

    def fail(*command, **kwargs):
        raise subprocess.CalledProcessError(
            1,
            command[0],
            output="child stdout marker",
            stderr="Traceback (most recent call last):\nValueError: exact child failure",
        )

    monkeypatch.setattr(compare_vllm.subprocess, "run", fail)

    with pytest.raises(RuntimeError) as error:
        run(args)

    message = str(error.value)
    assert "ValueError: exact child failure" in message
    assert "child stdout marker" in message
    assert "benchmarks.compare_vllm" in message
    assert "exit status 1" in message


def test_child_failure_detail_bounds_untrusted_output() -> None:
    """A noisy child cannot flood the parent log or hide the command context."""
    command = ["python", "-m", "benchmarks.compare_vllm"]
    error = subprocess.CalledProcessError(7, command, stderr="x" * 20_000)

    detail = _child_failure_detail("vllm", command, error)

    assert "vllm backend failed with exit status 7" in detail
    assert "Command: python -m benchmarks.compare_vllm" in detail
    assert len(detail) < 12_500
    assert "diagnostic output truncated" in detail


def test_process_memory_sampler_reports_peak_from_nvml(monkeypatch) -> None:
    """The sampler exposes driver-level memory without relying on Torch's allocator."""

    samples = iter((10 * 2**20, 14 * 2**20, 12 * 2**20))
    monkeypatch.setattr(compare_vllm, "_nvml_process_memory_bytes", lambda: next(samples))
    sampler = compare_vllm._ProcessMemorySampler()
    sampler._sample()
    sampler._sample()
    sampler._sample()

    assert sampler.available is True
    assert sampler.peak_memory_mb == 14.0


def test_process_memory_sampler_is_explicitly_unavailable(monkeypatch) -> None:
    """Missing NVML must remain None rather than becoming a misleading zero."""

    monkeypatch.setattr(compare_vllm, "_nvml_process_memory_bytes", lambda: None)
    sampler = compare_vllm._ProcessMemorySampler()
    sampler._sample()

    assert sampler.available is False
    assert sampler.peak_memory_mb is None


def test_nvml_process_memory_returns_none_when_driver_hides_usage(monkeypatch) -> None:
    """NVML process IDs without usage bytes are not valid memory evidence."""

    class FakeNvml:
        NVMLError = RuntimeError

        @staticmethod
        def nvmlInit():
            return None

        @staticmethod
        def nvmlDeviceGetHandleByIndex(_index):
            return object()

        @staticmethod
        def nvmlDeviceGetComputeRunningProcesses_v2(_handle):
            return [SimpleNamespace(pid=compare_vllm.os.getpid(), usedGpuMemory=None)]

    monkeypatch.setitem(compare_vllm.sys.modules, "pynvml", FakeNvml)
    monkeypatch.setattr(compare_vllm.torch.cuda, "current_device", lambda: 0)

    assert compare_vllm._nvml_process_memory_bytes() is None


def test_process_tree_pids_always_includes_current_process(monkeypatch) -> None:
    """The root benchmark process is included even when psutil is unavailable."""

    monkeypatch.setattr(compare_vllm.os, "getpid", lambda: 1234)
    monkeypatch.setitem(
        compare_vllm.sys.modules,
        "psutil",
        SimpleNamespace(Process=lambda: SimpleNamespace(children=lambda recursive: [])),
    )

    assert 1234 in compare_vllm._process_tree_pids()

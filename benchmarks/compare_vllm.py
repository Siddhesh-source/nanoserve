"""Compare NanoServe and vLLM on the same isolated GPU workload.

The benchmark deliberately keeps vLLM optional. NanoServe development and CI do
not install vLLM; a Linux CUDA environment runs the vLLM backend when selected.
"""

import argparse
import csv
import gc
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import threading
import time
from math import ceil
from pathlib import Path
from statistics import mean
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import torch

from nanoserve.cache import KVCacheConfig, PagedKVCache
from nanoserve.engine import HuggingFaceBackend, PrefillDecodeScheduler
from nanoserve.model import Model, load_model

PROMPTS = (
    "Explain why memory bandwidth matters during autoregressive decoding.",
    "Compare continuous batching with static batching for an inference server.",
    "Describe three practical ways to debug a Python GPU service.",
    "Why does a transformer inference engine need a key value cache?",
)
_MAX_CHILD_DIAGNOSTIC_CHARS = 12_000


def _process_tree_pids() -> set[int]:
    """Return this process and discoverable descendant process IDs."""

    pids = {os.getpid()}
    try:
        import psutil

        pids.update(child.pid for child in psutil.Process().children(recursive=True))
    except (ImportError, OSError):
        pass
    return pids


def _nvml_process_memory_bytes() -> int | None:
    """Return driver-reported GPU memory for this process tree, if available."""

    try:
        import pynvml
    except ImportError:
        return None
    try:
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(torch.cuda.current_device())
        getter = getattr(pynvml, "nvmlDeviceGetComputeRunningProcesses_v3", None)
        if getter is None:
            getter = pynvml.nvmlDeviceGetComputeRunningProcesses_v2
        processes = getter(handle)
        pids = _process_tree_pids()
        values = [
            int(process.usedGpuMemory)
            for process in processes
            if process.pid in pids and process.usedGpuMemory is not None
        ]
        return sum(values) if values else None
    except (AssertionError, RuntimeError, OSError, pynvml.NVMLError):
        return None


class _ProcessMemorySampler:
    """Sample driver-level process memory while one backend cell runs."""

    def __init__(self, interval_seconds: float = 0.05) -> None:
        self.interval_seconds = interval_seconds
        self.peak_bytes = 0
        self.available = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _sample(self) -> None:
        value = _nvml_process_memory_bytes()
        if value is not None:
            self.available = True
            self.peak_bytes = max(self.peak_bytes, value)

    def __enter__(self) -> "_ProcessMemorySampler":
        self._sample()

        def sample_loop() -> None:
            while not self._stop.wait(self.interval_seconds):
                self._sample()

        self._thread = threading.Thread(target=sample_loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_args: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self.interval_seconds * 2)
        self._sample()

    @property
    def peak_memory_mb(self) -> float | None:
        """Return sampled process memory in MiB, or None when NVML is absent."""

        return self.peak_bytes / 2**20 if self.available else None


def _parse_ints(value: str) -> Tuple[int, ...]:
    """Parse a comma-separated positive integer list."""
    values = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    if not values or any(item <= 0 for item in values):
        raise ValueError("expected a comma-separated list of positive integers")
    return values


def _version(name: str) -> str:
    """Return an installed package version without making it mandatory."""
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def _runtime_diagnostics(backend: str, model: str, args: argparse.Namespace) -> Dict[str, Any]:
    """Return non-secret runtime facts needed to diagnose a child process."""
    cuda_available = torch.cuda.is_available()
    return {
        "backend": backend,
        "model": model,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "executable": sys.executable,
        "torch": _version("torch"),
        "transformers": _version("transformers"),
        "vllm": _version("vllm"),
        "cuda_available": cuda_available,
        "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if cuda_available else "unavailable",
        "concurrencies": args.concurrencies,
        "max_new_tokens": args.max_new_tokens,
        "warmups": args.warmups,
        "repetitions": args.repetitions,
        "gpu_memory_utilization": args.gpu_memory_utilization,
    }


def _child_failure_detail(
    backend: str, command: Sequence[str], exc: subprocess.CalledProcessError
) -> str:
    """Format a child failure without hiding the traceback that explains it."""
    stdout = (exc.stdout or exc.output or "").strip()
    stderr = (exc.stderr or "").strip()
    combined = "\n".join(part for part in (stderr, stdout) if part)
    if not combined:
        combined = "<child process produced no stdout or stderr>"
    if len(combined) > _MAX_CHILD_DIAGNOSTIC_CHARS:
        combined = combined[-_MAX_CHILD_DIAGNOSTIC_CHARS:]
        combined = "[diagnostic output truncated to the last 12,000 characters]\n" + combined
    return (
        f"{backend} backend failed with exit status {exc.returncode}.\n"
        f"Command: {' '.join(command)}\n"
        f"Child output:\n{combined}"
    )


def _prompts(concurrency: int) -> List[str]:
    """Return deterministic prompts for one concurrency case."""
    return [PROMPTS[index % len(PROMPTS)] for index in range(concurrency)]


def _cache_for_model(
    model: Model, concurrency: int, prompt_tokens: int, max_new_tokens: int
) -> PagedKVCache:
    """Allocate enough paged KV capacity for one comparison case."""
    config = model.config
    kv_heads = getattr(config, "num_key_value_heads", config.num_attention_heads)
    capacity = concurrency * (prompt_tokens + max_new_tokens)
    blocks = ceil(capacity / 16) + concurrency
    return PagedKVCache(
        KVCacheConfig(
            blocks,
            16,
            config.num_hidden_layers,
            kv_heads,
            config.hidden_size // config.num_attention_heads,
            dtype=next(model.model.parameters()).dtype,
            device=model.device,
        )
    )


def _run_nanoserve_case(
    model: Model,
    prompts: Sequence[str],
    max_new_tokens: int,
    repetition: int,
    reuse_model_past: bool = False,
    append_model_past: bool = False,
    profile_stages: bool = False,
) -> Dict[str, Any]:
    """Run one NanoServe case through the real scheduler and paged cache."""
    encoded = [
        tuple(int(token) for token in model.encode(prompt)[0].tolist()) for prompt in prompts
    ]
    prompt_tokens = max(len(prompt) for prompt in encoded)
    cache = _cache_for_model(model, len(prompts), prompt_tokens, max_new_tokens)
    scheduler = PrefillDecodeScheduler(
        cache,
        max_batch_size=len(prompts),
        prefill_budget_tokens=len(prompts) * prompt_tokens,
        prefill_policy="insertion",
        prefill_chunk_size=prompt_tokens,
    )
    for index, prompt in enumerate(encoded):
        scheduler.submit(prompt, max_new_tokens, request_id=f"request-{index}")
    backend = HuggingFaceBackend(
        model,
        cache,
        use_direct_attention=False,
        reuse_model_past=reuse_model_past,
        append_model_past=append_model_past,
        profile_stages=profile_stages,
    )
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    with _ProcessMemorySampler() as memory_sampler:
        started = time.perf_counter()
        while scheduler.waiting_count or scheduler.running_count:
            scheduler.step(backend)
        torch.cuda.synchronize()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    metrics = scheduler.metrics()
    cache.clear_prefix_cache()
    cleanup_ok = int(
        scheduler.waiting_count == 0
        and scheduler.running_count == 0
        and cache.allocated_blocks == 0
        and cache.logical_tokens == 0
    )
    row = {
        "backend": "nanoserve",
        "repetition": repetition,
        "concurrency": len(prompts),
        "prompt_tokens": sum(len(prompt) for prompt in encoded),
        "generated_tokens": int(metrics["generated_tokens"]),
        "throughput_tokens_per_second": metrics["generated_tokens"] / elapsed,
        "elapsed_seconds": elapsed,
        "p95_ttft_ms": metrics["p95_ttft_ms"],
        "p95_inter_token_ms": metrics["p95_inter_token_ms"],
        "peak_gpu_memory_mb": torch.cuda.max_memory_allocated() / 2**20,
        "peak_process_gpu_memory_mb": memory_sampler.peak_memory_mb,
        "process_memory_source": "NVML process tree" if memory_sampler.available else None,
        "cleanup_ok": cleanup_ok,
        "measurement_note": "scheduler event timing and paged-cache cleanup",
    }
    row.update(
        {f"stage_{name}_ms": seconds * 1000 for name, seconds in backend.stage_metrics.items()}
    )
    del backend, scheduler, cache
    gc.collect()
    torch.cuda.empty_cache()
    return row


def _run_nanoserve(
    model_name: str,
    concurrencies: Iterable[int],
    max_new_tokens: int,
    warmups: int,
    repetitions: int,
    reuse_model_past: bool = False,
    append_model_past: bool = False,
    profile_stages: bool = False,
) -> List[Dict[str, Any]]:
    """Run the NanoServe matrix in the isolated child process."""
    if not torch.cuda.is_available():
        raise RuntimeError("NanoServe vLLM comparison requires CUDA")
    model = load_model(model_name, device="cuda", dtype=torch.float16)
    rows: List[Dict[str, Any]] = []
    for concurrency in concurrencies:
        prompts = _prompts(concurrency)
        for _ in range(warmups):
            _run_nanoserve_case(
                model,
                prompts,
                max_new_tokens,
                0,
                reuse_model_past,
                append_model_past,
                profile_stages,
            )
        for repetition in range(1, repetitions + 1):
            rows.append(
                _run_nanoserve_case(
                    model,
                    prompts,
                    max_new_tokens,
                    repetition,
                    reuse_model_past,
                    append_model_past,
                    profile_stages,
                )
            )
    return rows


def _run_vllm(
    model_name: str,
    concurrencies: Iterable[int],
    max_new_tokens: int,
    warmups: int,
    repetitions: int,
    gpu_memory_utilization: float,
) -> List[Dict[str, Any]]:
    """Run vLLM's offline batch API in the isolated child process."""
    try:
        from vllm import LLM, SamplingParams  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "vLLM backend selected but vllm is not installed. Run this benchmark "
            "in a Linux CUDA environment and install a vLLM release compatible "
            "with that environment."
        ) from exc
    llm = LLM(
        model=model_name,
        dtype="float16",
        max_model_len=256,
        gpu_memory_utilization=gpu_memory_utilization,
    )
    sampling = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=max_new_tokens)
    rows: List[Dict[str, Any]] = []
    for concurrency in concurrencies:
        prompts = _prompts(concurrency)
        for _ in range(warmups):
            llm.generate(prompts, sampling, use_tqdm=False)
        for repetition in range(1, repetitions + 1):
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            with _ProcessMemorySampler() as memory_sampler:
                started = time.perf_counter()
                outputs = llm.generate(prompts, sampling, use_tqdm=False)
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            generated = sum(len(output.outputs[0].token_ids) for output in outputs)
            rows.append(
                {
                    "backend": "vllm",
                    "repetition": repetition,
                    "concurrency": concurrency,
                    "prompt_tokens": sum(len(output.prompt_token_ids) for output in outputs),
                    "generated_tokens": generated,
                    "throughput_tokens_per_second": generated / elapsed,
                    "elapsed_seconds": elapsed,
                    "p95_ttft_ms": None,
                    "p95_inter_token_ms": None,
                    "peak_gpu_memory_mb": torch.cuda.max_memory_allocated() / 2**20,
                    "peak_process_gpu_memory_mb": memory_sampler.peak_memory_mb,
                    "process_memory_source": (
                        "NVML process tree" if memory_sampler.available else None
                    ),
                    "cleanup_ok": None,
                    "measurement_note": (
                        "vLLM offline completion timing; TTFT is unavailable "
                        "without a streaming server"
                    ),
                }
            )
    return rows


def _write_rows(rows: Sequence[Dict[str, Any]], output: Path, metadata: Dict[str, Any]) -> None:
    """Write raw comparison rows as CSV and JSON."""
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else []
    with output.with_suffix(".csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    output.with_suffix(".json").write_text(
        json.dumps({"metadata": metadata, "rows": rows}, indent=2), encoding="utf-8"
    )


def _write_chart(rows: Sequence[Dict[str, Any]], output: Path) -> None:
    """Write a throughput chart when matplotlib is available."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    backends = sorted({str(row["backend"]) for row in rows})
    concurrencies = sorted({int(row["concurrency"]) for row in rows})
    fig, axis = plt.subplots(figsize=(8, 4.5))
    for backend in backends:
        values = []
        for concurrency in concurrencies:
            samples = [
                float(row["throughput_tokens_per_second"])
                for row in rows
                if row["backend"] == backend and int(row["concurrency"]) == concurrency
            ]
            values.append(mean(samples) if samples else 0.0)
        axis.plot(concurrencies, values, marker="o", label=backend)
    axis.set_xlabel("Concurrent requests")
    axis.set_ylabel("Generated tokens per second")
    axis.set_title("NanoServe versus vLLM throughput")
    axis.grid(True, alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(output.with_suffix(".png"), dpi=140)
    plt.close(fig)


def _child(args: argparse.Namespace) -> None:
    """Execute one backend in an isolated process and write child JSON."""
    print(
        "NANOSERVE_BENCHMARK_RUNTIME "
        + json.dumps(_runtime_diagnostics(args.backend, args.model, args), sort_keys=True),
        file=sys.stderr,
        flush=True,
    )
    concurrencies = _parse_ints(args.concurrencies)
    if args.backend == "nanoserve":
        rows = _run_nanoserve(
            args.model,
            concurrencies,
            args.max_new_tokens,
            args.warmups,
            args.repetitions,
            getattr(args, "reuse_model_past", False),
            getattr(args, "append_model_past", False),
            getattr(args, "profile_stages", False),
        )
    else:
        rows = _run_vllm(
            args.model,
            concurrencies,
            args.max_new_tokens,
            args.warmups,
            args.repetitions,
            args.gpu_memory_utilization,
        )
    Path(args.child_output).write_text(json.dumps(rows, indent=2), encoding="utf-8")


def run(args: argparse.Namespace) -> Path:
    """Run selected backends in separate processes and aggregate evidence."""
    backends = tuple(item.strip() for item in args.backends.split(",") if item.strip())
    if not backends or any(item not in {"nanoserve", "vllm"} for item in backends):
        raise ValueError("backends must contain only nanoserve and vllm")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []
    for backend in backends:
        child_output = output.parent / f".{output.stem}-{backend}.json"
        command = [
            sys.executable,
            "-m",
            "benchmarks.compare_vllm",
            "--backend-run",
            "--backend",
            backend,
            "--model",
            args.model,
            "--concurrencies",
            args.concurrencies,
            "--max-new-tokens",
            str(args.max_new_tokens),
            "--warmups",
            str(args.warmups),
            "--repetitions",
            str(args.repetitions),
            "--gpu-memory-utilization",
            str(args.gpu_memory_utilization),
            "--child-output",
            str(child_output),
        ]
        if getattr(args, "reuse_model_past", False) and backend == "nanoserve":
            command.append("--reuse-model-past")
        if getattr(args, "append_model_past", False) and backend == "nanoserve":
            command.append("--append-model-past")
        if getattr(args, "profile_stages", False) and backend == "nanoserve":
            command.append("--profile-stages")
        try:
            child_env = os.environ.copy()
            child_env["PYTHONUNBUFFERED"] = "1"
            subprocess.run(
                command,
                check=True,
                env=child_env,
                capture_output=True,
                text=True,
            )
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(_child_failure_detail(backend, command, exc)) from exc
        rows.extend(json.loads(child_output.read_text(encoding="utf-8")))
        child_output.unlink()
    metadata = {
        "model": args.model,
        "backends": backends,
        "concurrencies": _parse_ints(args.concurrencies),
        "max_new_tokens": args.max_new_tokens,
        "warmups": args.warmups,
        "repetitions": args.repetitions,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": _version("torch"),
        "transformers": _version("transformers"),
        "vllm": _version("vllm"),
        "cuda_runtime": torch.version.cuda,
        "gpu": (torch.cuda.get_device_name(0) if torch.cuda.is_available() else "unavailable"),
        "reuse_model_past": getattr(args, "reuse_model_past", False),
        "append_model_past": getattr(args, "append_model_past", False),
        "profile_stages": getattr(args, "profile_stages", False),
    }
    _write_rows(rows, output, metadata)
    _write_chart(rows, output)
    return output


def main() -> None:
    """Parse comparison options and execute the selected mode."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    parser.add_argument("--output", type=Path, default=Path("results/vllm_comparison"))
    parser.add_argument("--backends", default="nanoserve")
    parser.add_argument("--concurrencies", default="1,4,16,32")
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--backend-run", action="store_true")
    parser.add_argument("--backend", choices=("nanoserve", "vllm"))
    parser.add_argument("--child-output", type=Path)
    parser.add_argument(
        "--reuse-model-past",
        action="store_true",
        help="Retain per-request model KV state to reduce paged-cache reconstruction.",
    )
    parser.add_argument(
        "--profile-stages",
        action="store_true",
        help="Synchronize and record prefill/decode/cache/sampling stage timings.",
    )
    parser.add_argument(
        "--append-model-past",
        action="store_true",
        help="Preallocate and append retained model KV without full-past compaction.",
    )
    args = parser.parse_args()
    if args.backend_run:
        if args.backend is None or args.child_output is None:
            raise ValueError("--backend-run requires --backend and --child-output")
        _child(args)
    else:
        try:
            print(run(args))
        except RuntimeError as exc:
            parser.error(str(exc))


if __name__ == "__main__":
    main()

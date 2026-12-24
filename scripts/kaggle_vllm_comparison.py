"""Run the controlled NanoServe versus vLLM matrix on a Kaggle GPU kernel."""

import subprocess
import sys
from pathlib import Path

import torch

REPOSITORY = "https://github.com/Siddhesh-source/nanoserve.git"
BRANCH = "master"


def main() -> None:
    """Clone the tested revision and run the real-model comparison matrix."""

    print(
        "RUNTIME",
        {
            "python": sys.version,
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        flush=True,
    )
    if not torch.cuda.is_available():
        raise RuntimeError("Kaggle kernel did not receive a CUDA device")
    subprocess.run(
        ["git", "clone", "--depth", "1", "--branch", BRANCH, REPOSITORY, "nanoserve"],
        check=True,
    )
    project = Path("nanoserve")
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "--quiet", "--no-deps", "-e", "."],
        cwd=project,
        check=True,
    )
    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "vllm"], check=True)
    command = [
        sys.executable,
        "-m",
        "benchmarks.compare_vllm",
        "--backends",
        "nanoserve,vllm",
        "--model",
        "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        "--concurrencies",
        "1,4,16,32",
        "--warmups",
        "1",
        "--repetitions",
        "3",
        "--max-new-tokens",
        "8",
        "--gpu-memory-utilization",
        "0.85",
        "--reuse-model-past",
        "--append-model-past",
        "--profile-stages",
        "--output",
        "results/vllm_comparison_phase22",
    ]
    print("COMMAND", " ".join(command), flush=True)
    result = subprocess.run(command, cwd=project, check=False)
    for path in (project / "results").glob("vllm_comparison_phase22.*"):
        print("ARTIFACT", path, flush=True)
    raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()

"""Run the Linux/Triton direct-decode promotion gate on Kaggle."""

import subprocess
import sys
from pathlib import Path

REPOSITORY = "https://github.com/Siddhesh-source/nanoserve.git"
BRANCH = "master"


def run(command: list[str], cwd: Path | None = None) -> None:
    """Run a promotion-gate command and stop on failure."""

    print("COMMAND", " ".join(command), flush=True)
    subprocess.run(command, cwd=cwd, check=True)


def main() -> None:
    """Clone the pushed revision, validate Triton, and run direct comparisons."""

    run(["git", "clone", "--depth", "1", "--branch", BRANCH, REPOSITORY, "nanoserve"])
    project = Path("nanoserve")
    run(
        [sys.executable, "-m", "pip", "install", "--quiet", "--no-deps", "-e", ".[triton]"], project
    )
    run([sys.executable, "scripts/check_acceleration_env.py"], project)
    run([sys.executable, "-m", "pytest", "tests/test_paged_attention.py", "-q"], project)
    common = [
        sys.executable,
        "-m",
        "benchmarks.retained_kv_capacity",
        "--device",
        "cuda",
        "--prompt-tokens",
        "128",
        "--max-new-tokens",
        "8",
        "--concurrencies",
        "1,4,16,32",
        "--warmups",
        "1",
        "--repetitions",
        "3",
    ]
    run(common + ["--decode-path", "generic", "--output", "results/direct_gate_generic"], project)
    run(
        common + ["--decode-path", "direct_triton", "--output", "results/direct_gate_triton"],
        project,
    )


if __name__ == "__main__":
    main()

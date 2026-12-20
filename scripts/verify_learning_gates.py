"""Verify that implementation changes include both learning quality reports."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path
from typing import Iterable, List

IMPLEMENTATION_PREFIXES = ("nanoserve/", "tests/", "benchmarks/", "examples/")
IMPLEMENTATION_FILES = {"setup.py", "requirements.txt", "constraints.txt", "Makefile"}


def changed_files(base: str) -> List[str]:
    """Return paths changed from ``base`` to the current checkout."""

    result = subprocess.run(
        ["git", "diff", "--name-only", f"{base}...HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return [line.strip().replace("\\", "/") for line in result.stdout.splitlines() if line.strip()]


def is_implementation_change(path: str) -> bool:
    """Return whether a path can change runtime or verification behavior."""

    return path in IMPLEMENTATION_FILES or path.startswith(IMPLEMENTATION_PREFIXES)


def _markdown_reports(paths: Iterable[str], report_type: str) -> List[str]:
    """Select changed Markdown reports for one mandatory gate."""

    prefix = f"docs/learning/{report_type}-reports/"
    return [path for path in paths if path.startswith(prefix) and path.endswith(".md")]


def verify(base: str) -> List[str]:
    """Return validation errors for the implementation diff from ``base``."""

    paths = changed_files(base)
    implementation = [path for path in paths if is_implementation_change(path)]
    if not implementation:
        return []

    errors: List[str] = []
    for report_type in ("critic", "optimization"):
        reports = _markdown_reports(paths, report_type)
        if not reports:
            errors.append(
                f"implementation changes require a docs/learning/{report_type}-reports/*.md report"
            )
            continue
        for report in reports:
            content = Path(report).read_text(encoding="utf-8")
            if len(content.strip()) < 80:
                errors.append(f"learning gate report is empty or too short: {report}")
    return errors


def main() -> int:
    """Run the learning-gate verifier and return a process exit code."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, help="base commit to compare against")
    args = parser.parse_args()
    errors = verify(args.base)
    if errors:
        print("Learning quality gate failed:")
        for error in errors:
            print(f"- {error}")
        return 1
    print(
        "Learning quality gate passed: implementation changes have critic and optimization reports."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

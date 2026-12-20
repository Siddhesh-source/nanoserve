"""Tests for the mandatory post-implementation learning-gate verifier."""

from scripts.verify_learning_gates import _markdown_reports, is_implementation_change


def test_runtime_and_test_paths_are_implementation_changes() -> None:
    assert is_implementation_change("nanoserve/engine/scheduler.py")
    assert is_implementation_change("tests/test_engine.py")
    assert is_implementation_change("requirements.txt")
    assert not is_implementation_change("docs/learning/progress.md")


def test_report_selector_requires_the_two_distinct_gate_directories() -> None:
    paths = [
        "docs/learning/critic-reports/phase.md",
        "docs/learning/optimization-reports/phase.md",
        "docs/learning/progress.md",
    ]

    assert _markdown_reports(paths, "critic") == ["docs/learning/critic-reports/phase.md"]
    assert _markdown_reports(paths, "optimization") == [
        "docs/learning/optimization-reports/phase.md"
    ]

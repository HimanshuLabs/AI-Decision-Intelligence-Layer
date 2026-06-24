"""Tests for deterministic final-validation helpers."""

from __future__ import annotations

from datetime import UTC, datetime

from project5_ai.validation.final_validation import (
    FinalValidationReport,
    ValidationCheck,
    find_tracked_runtime_violations,
)


def test_tracked_runtime_guard_allows_only_intended_placeholders() -> None:
    violations = find_tracked_runtime_violations(
        [
            "data/generated/.gitkeep",
            "logs/.gitkeep",
            ".env.example",
        ]
    )

    assert violations == []


def test_tracked_runtime_guard_detects_generated_runtime_and_secret_paths() -> None:
    violations = find_tracked_runtime_violations(
        [
            "data/generated/documents.jsonl",
            "logs/api.log",
            ".airflow-local/airflow.db",
            ".venv-airflow/bin/python",
            "src/project5_ai/__pycache__/app.pyc",
            ".env.local",
            "project5_ai.egg-info/PKG-INFO",
        ]
    )

    assert violations == [
        ".airflow-local/airflow.db",
        ".env.local",
        ".venv-airflow/bin/python",
        "data/generated/documents.jsonl",
        "logs/api.log",
        "project5_ai.egg-info/PKG-INFO",
        "src/project5_ai/__pycache__/app.pyc",
    ]


def test_final_validation_report_fails_when_any_check_fails() -> None:
    report = FinalValidationReport(
        generated_at=datetime(2026, 6, 24, tzinfo=UTC),
        repo_root="/tmp/project5",
        branch="main",
        head_commit="abc1234",
        checks=(
            ValidationCheck(
                name="pytest_full",
                status="pass",
                observed="912 passed",
            ),
            ValidationCheck(
                name="ruff_full",
                status="fail",
                observed="one lint error",
            ),
        ),
    )

    assert report.overall_status == "fail"
    assert report.to_dict()["overall_status"] == "fail"

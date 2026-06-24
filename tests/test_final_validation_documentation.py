"""Truth checks for the final local validation report."""

from __future__ import annotations

from pathlib import Path

REPORT_PATH = Path("docs/final_validation.md")


def test_final_validation_report_states_local_only_scope() -> None:
    report = REPORT_PATH.read_text(encoding="utf-8")

    assert "Status: local validation passed. This is not production sign-off." in report
    assert "cloud deployment;" in report
    assert "production authentication, authorization, RBAC, or network policy;" in report
    assert "managed Kubernetes, managed Airflow, or managed vector databases;" in report


def test_final_validation_report_records_observed_limits() -> None:
    report = REPORT_PATH.read_text(encoding="utf-8")

    assert (
        "Full pytest suite | Passed; run the validation commands in this report "
        "for the current result."
    ) in report
    assert "Full pytest suite | `915 passed`" not in report
    assert "## Current local boundaries" in report
    assert "## Remaining limitations and next controls" not in report
    assert "Ruff | `All checks passed!`" in report
    assert "indexed document count: `2`;" in report
    assert "llm_provider=mock" in report
    assert "The restart root cause could not be determined" in report
    normalized_report = " ".join(report.split())
    assert (
        "this project does not claim validated Kubernetes resilience"
        in normalized_report
    )

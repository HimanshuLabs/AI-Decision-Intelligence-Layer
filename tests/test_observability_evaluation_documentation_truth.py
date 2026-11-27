"""Truth-contract tests for evaluation and observability documentation."""

from __future__ import annotations

from pathlib import Path

EVALUATION_DOC = Path("docs/rag_evaluation.md")
API_OPERATIONS_DOC = Path("docs/retrieval_api_operations.md")
OPERATIONS_RUNBOOK = Path("docs/operations_runbook.md")


def section_between(text: str, start: str, end: str) -> str:
    """Return the content between two required headings."""
    assert start in text
    assert end in text
    return text.split(start, maxsplit=1)[1].split(end, maxsplit=1)[0]


def test_evaluation_documentation_states_runner_and_no_fixed_test_count() -> None:
    text = EVALUATION_DOC.read_text(encoding="utf-8")
    limitations = section_between(text, "## Current limitations", "## Validation")

    assert "scripts/run_rag_evaluation.py" in text
    assert "- command-line evaluation runner" in text
    assert "- command-line evaluation runner" not in limitations
    assert "690 passed" not in text
    assert "historical fixed repository-wide test count" in text


def test_api_operations_documentation_states_local_observability_assets() -> None:
    text = API_OPERATIONS_DOC.read_text(encoding="utf-8")

    assert "Implemented local observability components:" in text
    assert "monitoring/prometheus/project5-prometheus.yml" in text
    assert "monitoring/grafana/" in text
    assert "docker-compose.observability.yml" in text
    assert "Prometheus server configuration for Project 5." not in text
    assert "Prometheus server configuration for AI-Decision-Intelligence-Layer." not in text
    assert "Grafana dashboard panels for Project 5." not in text
    assert "Grafana dashboard panels for AI-Decision-Intelligence-Layer." not in text


def test_api_operations_documentation_states_evaluation_is_implemented() -> None:
    text = API_OPERATIONS_DOC.read_text(encoding="utf-8")

    assert "implemented RAG evaluation dataset and metrics" in text
    assert "future RAG evaluation metrics" not in text


def test_operations_runbook_states_current_observability_scope() -> None:
    text = OPERATIONS_RUNBOOK.read_text(encoding="utf-8")

    assert "Implemented separately after this original runbook section:" in text
    assert "Prometheus/Grafana observability" in text
    assert "deterministic RAG evaluation" in text
    assert "deterministic local alert evaluation" in text
    assert "\nAirflow orchestration\n" not in text
    assert "\nPrometheus metrics\n" not in text
    assert "Still not implemented:" in text
    assert "PostgreSQL-backed watermark store" in text
    assert "cloud vector database integration" in text

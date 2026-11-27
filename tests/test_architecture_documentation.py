"""Truth-contract tests for the AI-Decision-Intelligence-Layer architecture document."""

from __future__ import annotations

from pathlib import Path

ARCHITECTURE_PATH = Path("docs/architecture.md")
README_PATH = Path("README.md")


def normalized_architecture() -> str:
    """Return normalized architecture-document text."""
    return " ".join(ARCHITECTURE_PATH.read_text(encoding="utf-8").split())


def test_architecture_document_exists_and_states_retrieval_first_boundary() -> None:
    architecture = normalized_architecture()

    assert ARCHITECTURE_PATH.is_file()
    assert "Retrieval is the evidence layer." in architecture
    assert "Optional LLM generation happens only after retrieval" in architecture
    assert "insufficient-evidence outcome" in architecture


def test_architecture_document_covers_projects_one_through_four() -> None:
    architecture = normalized_architecture()

    for project in (
        "| Real-time-personalization-pipeline |",
        "| Batch-Lakehouse-Marketing-Analytics |",
        "| Batch-Lakehouse-Marketing-Analytics, warehouse layer |",
        "| ML-Pipeline-Anomaly-Detection |",
    ):
        assert project in architecture


def test_architecture_document_states_current_execution_boundaries() -> None:
    architecture = normalized_architecture()

    expected_boundaries = (
        "Cloud deployment",
        "Managed vector database",
        "Production Airflow deployment or executor configuration",
        "Production Kubernetes runtime",
        "Enterprise authentication, SSO, or RBAC",
        "SQL execution through the query router",
        "Live anomaly or metrics backend execution through the router",
        "External paid LLM APIs",
    )

    for boundary in expected_boundaries:
        assert boundary in architecture


def test_readme_links_to_architecture_document() -> None:
    readme = README_PATH.read_text(encoding="utf-8")

    assert "docs/architecture.md" in readme

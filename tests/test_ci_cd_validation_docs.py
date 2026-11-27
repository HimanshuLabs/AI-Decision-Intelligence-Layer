"""Tests for CI/CD validation documentation."""

from __future__ import annotations

from pathlib import Path

DOC_PATH = Path("docs/ci_cd_validation.md")


def read_doc() -> str:
    """Return the CI/CD validation documentation text."""
    return DOC_PATH.read_text(encoding="utf-8")


def test_ci_cd_validation_doc_exists() -> None:
    assert DOC_PATH.exists()


def test_ci_cd_doc_describes_workflow_jobs() -> None:
    doc = read_doc()

    assert ".github/workflows/project5-validation.yml" in doc
    assert "Repository guard" in doc
    assert "App validation" in doc
    assert "Docker build" in doc
    assert "Airflow DAG parse" in doc


def test_ci_cd_doc_documents_validation_commands() -> None:
    doc = read_doc()

    assert "python -m pytest -q" in doc
    assert "python -m ruff check ." in doc
    assert "docker compose -f docker-compose.api.yml config" in doc
    assert "docker build -t project5-rag-api:ci ." in doc
    assert "DagBag" in doc
    assert "dagbag.dags.get" in doc


def test_ci_cd_doc_documents_container_test_recipe() -> None:
    doc = read_doc()

    assert "docker run --rm -v \"$PWD\":/src:ro python:3.14-slim" in doc
    assert "--exclude=./.venv --exclude=./.git --exclude=./data/generated" in doc
    assert "python -m pytest -q -p no:cacheprovider" in doc
    assert "Do not run Python or pip on the host" in doc


def test_ci_cd_doc_documents_local_first_boundaries() -> None:
    doc = read_doc()

    assert "does not require:" in doc
    assert "Ollama" in doc
    assert "OpenAI" in doc
    assert "live PostgreSQL" in doc
    assert "live Prometheus" in doc
    assert "live Grafana" in doc
    assert "Airflow webserver" in doc
    assert "generated vector index artifacts" in doc


def test_ci_cd_doc_does_not_claim_deployment() -> None:
    doc = read_doc().lower()

    assert "does not deploy ai-decision-intelligence-layer" in doc
    assert "push images to a registry" in doc
    assert "run kubernetes" in doc
    assert "promote changes to any environment" in doc

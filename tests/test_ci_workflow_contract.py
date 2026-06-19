"""Tests for the Project 5 GitHub Actions workflow contract."""

from __future__ import annotations

from pathlib import Path

WORKFLOW_PATH = Path(".github/workflows/project5-validation.yml")


def read_workflow() -> str:
    """Return the Project 5 validation workflow text."""
    return WORKFLOW_PATH.read_text(encoding="utf-8")


def test_validation_workflow_exists() -> None:
    assert WORKFLOW_PATH.exists()


def test_workflow_runs_on_push_pull_request_and_manual_dispatch() -> None:
    workflow = read_workflow()

    assert "push:" in workflow
    assert "pull_request:" in workflow
    assert "workflow_dispatch:" in workflow
    assert "branches:" in workflow
    assert "- main" in workflow


def test_workflow_has_repository_guard_job() -> None:
    workflow = read_workflow()

    assert "repository-guard:" in workflow
    assert "Block generated, cache, venv, and local runtime artifacts" in workflow
    assert "Scan tracked files for obvious secret patterns" in workflow
    assert "data/generated" in workflow
    assert ".venv-airflow" in workflow
    assert ".airflow-local" in workflow
    assert "OPENAI_API_KEY" in workflow
    assert "AWS_SECRET_ACCESS_KEY" in workflow


def test_workflow_runs_app_validation_without_external_services() -> None:
    workflow = read_workflow()

    assert "app-validation:" in workflow
    assert 'python-version: "3.14"' in workflow
    assert "python -m pip install --upgrade pip==25.3" in workflow
    assert 'python -m pip install -e ".[dev]"' in workflow
    assert "python -m pytest -q" in workflow
    assert "python -m ruff check ." in workflow


def test_workflow_builds_api_docker_image() -> None:
    workflow = read_workflow()

    assert "docker-build:" in workflow
    assert "docker compose -f docker-compose.api.yml config" in workflow
    assert "docker build -t project5-rag-api:ci ." in workflow


def test_workflow_parses_airflow_dag_in_separate_job() -> None:
    workflow = read_workflow()

    assert "airflow-dag-parse:" in workflow
    assert 'AIRFLOW_VERSION="3.2.2"' in workflow
    assert "apache-airflow==${AIRFLOW_VERSION}" in workflow
    assert "constraints-${AIRFLOW_VERSION}" in workflow
    assert "DagBag" in workflow
    assert "project5_local_rag_pipeline" in workflow


def test_workflow_does_not_require_paid_or_local_llm_services() -> None:
    workflow = read_workflow().lower()

    assert "ollama serve" not in workflow
    assert "openai" not in workflow
    assert "anthropic" not in workflow
    assert "pinecone" not in workflow
    assert "databricks" not in workflow

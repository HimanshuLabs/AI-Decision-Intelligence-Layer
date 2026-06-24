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
    assert "':!.github/workflows/project5-validation.yml'" in workflow
    assert "':!tests/test_ci_workflow_contract.py'" in workflow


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
    assert "dagbag.dags.get" in workflow
    assert "project5_local_rag_pipeline" in workflow


def test_workflow_does_not_require_paid_or_local_llm_services() -> None:
    workflow = read_workflow()
    workflow_lower = workflow.lower()

    assert "ollama serve" not in workflow_lower
    assert "ollama pull" not in workflow_lower
    assert "ollama/ollama" not in workflow_lower
    assert "${{ secrets.openai_api_key }}" not in workflow_lower
    assert "${{ secrets.anthropic_api_key }}" not in workflow_lower
    assert "${{ secrets.pinecone_api_key }}" not in workflow_lower
    assert "pinecone-client" not in workflow_lower
    assert "databricks-cli" not in workflow_lower

    # Secret-pattern scanning is allowed and expected. It proves CI blocks leaked
    # provider keys without requiring those providers at runtime.
    assert "OPENAI_API_KEY" in workflow
    assert "ANTHROPIC_API_KEY" in workflow

def test_secret_guard_uses_identifier_boundary_before_generic_assignments() -> None:
    """Prevent identifier suffixes such as is_env_secret from failing CI."""
    import pathlib

    workflow = pathlib.Path(
        ".github/workflows/project5-validation.yml"
    ).read_text()

    assert (
        "(^|[^[:alnum:]_])(password|api[_-]?key|secret)[[:space:]]*="
        in workflow
    )

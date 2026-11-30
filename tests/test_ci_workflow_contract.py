"""Tests for the AI-Decision-Intelligence-Layer GitHub Actions workflow contract."""

from __future__ import annotations

from pathlib import Path

WORKFLOW_PATH = Path(".github/workflows/project5-validation.yml")


def read_workflow() -> str:
    """Return the AI-Decision-Intelligence-Layer validation workflow text."""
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
    assert "python3 scripts/check_secret_patterns.py" in workflow


def test_workflow_runs_app_validation_without_external_services() -> None:
    workflow = read_workflow()

    assert "app-validation:" in workflow
    assert 'python-version: "3.14"' in workflow
    assert "python -m pip install --upgrade pip==25.3" in workflow
    assert 'python -m pip install -e ".[dev]" --constraint constraints.txt' in workflow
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


def test_secret_guard_step_runs_the_tested_script() -> None:
    """The workflow must run the guard script that the tests import."""
    workflow = read_workflow()

    assert Path("scripts/check_secret_patterns.py").is_file()
    assert workflow.count("python3 scripts/check_secret_patterns.py") == 1
    assert "git grep" not in workflow
    assert "[[:alnum:]_]" not in workflow

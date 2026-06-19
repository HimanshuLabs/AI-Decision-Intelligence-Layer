"""Contract tests for Project 5 GitHub Actions validation workflow."""

from __future__ import annotations

from pathlib import Path

WORKFLOW_PATH = Path(".github/workflows/project5-validation.yml")


def workflow_source() -> str:
    return WORKFLOW_PATH.read_text(encoding="utf-8")


def test_project5_validation_workflow_exists() -> None:
    assert WORKFLOW_PATH.exists()


def test_project5_validation_workflow_runs_app_validation() -> None:
    source = workflow_source()

    assert "app-validation:" in source
    assert "actions/checkout@v6" in source
    assert "actions/setup-python@v6" in source
    assert 'python-version: "3.14"' in source
    assert "python -m pip install --upgrade pip==25.3" in source
    assert 'python -m pip install -e ".[dev]"' in source
    assert "python -m pytest -q" in source
    assert "python -m ruff check ." in source


def test_project5_validation_workflow_runs_airflow_dag_parse_only() -> None:
    source = workflow_source()

    assert "airflow-dag-parse:" in source
    assert 'AIRFLOW_VERSION="3.2.2"' in source
    assert "constraints-${AIRFLOW_VERSION}/constraints-${PYTHON_VERSION}.txt" in source
    assert '"apache-airflow==${AIRFLOW_VERSION}"' in source
    assert "from airflow.dag_processing.dagbag import DagBag" in source
    assert "project5_local_rag_pipeline" in source
    assert "preflight_environment" in source
    assert "emit_pipeline_status" in source


def test_project5_validation_workflow_does_not_start_airflow_services() -> None:
    source = workflow_source()

    assert "airflow api-server" not in source
    assert "airflow scheduler" not in source
    assert "airflow dag-processor" not in source
    assert "airflow triggerer" not in source
    assert "--port 8085" not in source
    assert "--port 8080" not in source

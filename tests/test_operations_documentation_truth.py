"""Truth-contract tests for operations and Airflow documentation."""

from __future__ import annotations

from pathlib import Path

AIRFLOW_DOC_PATH = Path("docs/airflow_local_runtime.md")
OPERATIONS_DOC_PATH = Path("docs/operations_runbook.md")
CI_WORKFLOW_PATH = Path(".github/workflows/project5-validation.yml")


def normalized_text(path: Path) -> str:
    """Return normalized UTF-8 text from a repository document."""
    return " ".join(path.read_text(encoding="utf-8").split())


def test_airflow_documentation_states_ci_dag_parse_validation() -> None:
    airflow_doc = normalized_text(AIRFLOW_DOC_PATH)
    workflow = CI_WORKFLOW_PATH.read_text(encoding="utf-8")

    assert "GitHub Actions DAG parse validation is implemented separately" in airflow_doc
    assert "airflow-dag-parse" in workflow
    assert "GitHub Actions DAG parse test" not in (
        AIRFLOW_DOC_PATH.read_text(encoding="utf-8").split(
            "Not implemented in the local Airflow runtime:", maxsplit=1
        )[1]
    )


def test_operations_runbook_does_not_claim_airflow_and_docker_are_unimplemented() -> None:
    operations_doc = OPERATIONS_DOC_PATH.read_text(encoding="utf-8")

    assert "before Airflow, Docker, or Kubernetes are introduced" not in operations_doc
    assert "Airflow orchestration is not implemented in this checkpoint." not in operations_doc
    assert "Docker runtime is not implemented in this checkpoint." not in operations_doc

    assert "docs/airflow_local_runtime.md" in operations_doc
    assert "docs/docker_api_runtime.md" in operations_doc


def test_operations_runbook_preserves_local_operator_boundary() -> None:
    operations_doc = normalized_text(OPERATIONS_DOC_PATH)

    assert "operator utilities, not production schedulers" in operations_doc
    assert "does not start or manage the separate local Airflow runtime" in operations_doc
    assert "the API Docker runtime" in operations_doc

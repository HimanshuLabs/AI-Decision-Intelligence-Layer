"""Documentation truth checks for local operations scripts."""

from pathlib import Path

RUNBOOK = Path("docs/operations_runbook.md")


def test_operations_runbook_documents_local_operator_scripts() -> None:
    text = RUNBOOK.read_text(encoding="utf-8")

    assert "## Local operations scripts" in text
    assert "scripts/check_pipeline_status.py" in text
    assert "scripts/smoke_api.py" in text
    assert "scripts/run_local_pipeline.py" in text


def test_operations_runbook_documents_pipeline_stage_order() -> None:
    text = RUNBOOK.read_text(encoding="utf-8")

    expected_order = [
        "extract",
        "generate",
        "validate",
        "chunk",
        "embed",
        "index",
        "status",
    ]

    start = text.index("Full pipeline order:")
    section = text[start : start + 400]

    previous_position = -1
    for stage in expected_order:
        position = section.index(stage)
        assert position > previous_position
        previous_position = position


def test_operations_runbook_documents_script_boundaries() -> None:
    text = RUNBOOK.read_text(encoding="utf-8")

    required_boundary_claims = [
        "read-only",
        "does not start the API",
        "no Ollama required",
        "no paid APIs required",
        "generated runtime artifacts stay under `data/generated/`",
        "generated runtime artifacts must not be staged or committed",
    ]

    for claim in required_boundary_claims:
        assert claim in text


def test_operations_runbook_states_current_orchestration_boundaries() -> None:
    text = RUNBOOK.read_text(encoding="utf-8")

    assert "Airflow orchestration is not implemented in this checkpoint." not in text
    assert "Docker runtime is not implemented in this checkpoint." not in text

    assert "Local Airflow orchestration is implemented separately; see" in text
    assert "`docs/airflow_local_runtime.md`." in text
    assert "The API Docker runtime is implemented separately; see" in text
    assert "`docs/docker_api_runtime.md`." in text
    assert "A local kind Kubernetes runtime is implemented separately; see" in text
    assert "`docs/kubernetes_local_runtime.md`." in text

    assert "Kubernetes runtime is not implemented in this checkpoint." not in text
    assert "Cloud deployment is not implemented in this checkpoint." in text
    assert "Production Kubernetes deployment is not implemented in this checkpoint." in text

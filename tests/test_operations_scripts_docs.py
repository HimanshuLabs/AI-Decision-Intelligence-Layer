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


def test_operations_runbook_does_not_overclaim_orchestration_runtime() -> None:
    text = RUNBOOK.read_text(encoding="utf-8")

    limitation_claims = [
        "Airflow orchestration is not implemented in this checkpoint.",
        "Docker runtime is not implemented in this checkpoint.",
        "Kubernetes runtime is not implemented in this checkpoint.",
        "Cloud deployment is not implemented in this checkpoint.",
    ]

    for claim in limitation_claims:
        assert claim in text

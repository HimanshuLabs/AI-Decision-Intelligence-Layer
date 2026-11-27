"""Truth-contract tests for console API operations documentation."""

from __future__ import annotations

from pathlib import Path

DOC_PATH = Path("docs/retrieval_api_operations.md")


def test_api_operations_documents_console_and_safe_index_summary() -> None:
    text = DOC_PATH.read_text(encoding="utf-8")

    required = (
        "# Retrieval API and Decision Intelligence Console Operations",
        "### `GET /console`",
        "### `GET /index/summary`",
        "existing FastAPI process",
        "excluded from OpenAPI",
        "raw vectors",
        "prompt content",
        "high-watermark summary",
    )

    for item in required:
        assert item in text


def test_api_operations_states_current_project_one_only_sample_boundary() -> None:
    text = DOC_PATH.read_text(encoding="utf-8")

    required = (
        "## Current sample corpus boundary",
        "two deterministic Real-time-personalization-pipeline",
        "`evt_sample_001` and `evt_sample_002`",
        "Batch-Lakehouse-Marketing-Analytics (with its warehouse layer) and "
        "ML-Pipeline-Anomaly-Detection",
        "runtime evidence is not currently indexed",
        "insufficient evidence rather than inventing an answer",
    )

    for item in required:
        assert item in text

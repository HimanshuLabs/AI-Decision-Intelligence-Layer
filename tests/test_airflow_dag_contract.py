"""Static contract tests for the AI-Decision-Intelligence-Layer Airflow DAG.

These tests intentionally do not import Airflow. The main AI-Decision-Intelligence-Layer app test
environment must stay Airflow-free; Airflow parsing is validated separately
with the isolated Airflow runtime.
"""

from __future__ import annotations

import ast
from pathlib import Path

DAG_PATH = Path("dags/project5_local_rag_pipeline.py")

EXPECTED_TASK_IDS = [
    "preflight_environment",
    "extract_sources",
    "generate_documents",
    "validate_documents",
    "chunk_documents",
    "incremental_index",
    "run_rag_evaluation",
    "evaluate_alerts",
    "emit_pipeline_status",
]

EXPECTED_STAGES = [
    "preflight",
    "extract",
    "generate",
    "validate",
    "chunk",
    "index",
    "evaluate",
    "alerts",
    "status",
]


def dag_source() -> str:
    return DAG_PATH.read_text(encoding="utf-8")


def test_project5_airflow_dag_file_exists() -> None:
    assert DAG_PATH.exists()


def test_project5_airflow_dag_uses_airflow3_public_imports() -> None:
    source = dag_source()

    assert "from airflow.sdk import DAG" in source
    assert "from airflow.providers.standard.operators.bash import BashOperator" in source
    assert "from airflow import DAG" not in source
    assert "airflow.operators.bash" not in source


def test_project5_airflow_dag_keeps_airflow_thin() -> None:
    source = dag_source()

    assert "scripts/run_local_pipeline.py" in source
    assert ".venv/bin/python" in source
    assert ".venv-airflow" not in source
    assert "scripts/extract_sources.py" not in source
    assert "scripts/generate_documents.py" not in source
    assert "scripts/incremental_index.py" not in source


def test_project5_airflow_dag_uses_pairwise_task_chaining() -> None:
    source = dag_source()

    assert "from itertools import pairwise" in source
    assert "pairwise(tasks)" in source
    assert "strict=True" not in source
    assert "zip(tasks, tasks[1:])" not in source


def test_project5_airflow_dag_declares_expected_stage_order() -> None:
    tree = ast.parse(dag_source())
    stages_assignment = next(
        node
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "STAGES"
            for target in node.targets
        )
    )

    assert isinstance(stages_assignment.value, ast.List)

    pairs = [
        (item.elts[0].value, item.elts[1].value)
        for item in stages_assignment.value.elts
        if isinstance(item, ast.Tuple)
    ]

    assert [task_id for task_id, _stage in pairs] == EXPECTED_TASK_IDS
    assert [stage for _task_id, stage in pairs] == EXPECTED_STAGES


def test_project5_airflow_dag_is_manual_local_pipeline() -> None:
    source = dag_source()

    assert 'DAG_ID = "project5_local_rag_pipeline"' in source
    assert "dag_id=DAG_ID" in source
    assert "schedule=None" in source
    assert "catchup=False" in source
    assert "max_active_runs=1" in source
    assert "--mode" in source
    assert "sample" in source
    assert "--pretty" in source

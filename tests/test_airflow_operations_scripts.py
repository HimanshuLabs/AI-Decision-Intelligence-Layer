"""Contract tests for AI-Decision-Intelligence-Layer local Airflow operation scripts."""

from __future__ import annotations

import os
import stat
from pathlib import Path

START_SCRIPT = Path("scripts/start_airflow_local.sh")
STOP_SCRIPT = Path("scripts/stop_airflow_local.sh")


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def test_airflow_operation_scripts_exist_and_are_executable() -> None:
    assert START_SCRIPT.exists()
    assert STOP_SCRIPT.exists()

    assert os.access(START_SCRIPT, os.X_OK)
    assert os.access(STOP_SCRIPT, os.X_OK)

    assert START_SCRIPT.stat().st_mode & stat.S_IXUSR
    assert STOP_SCRIPT.stat().st_mode & stat.S_IXUSR


def test_start_script_enforces_project5_airflow_port_boundary() -> None:
    source = read(START_SCRIPT)

    assert 'AIRFLOW_PORT="${PROJECT5_AIRFLOW_PORT:-8085}"' in source
    assert '[[ "${AIRFLOW_PORT}" != "8085" ]]' in source
    assert "AI-Decision-Intelligence-Layer Airflow must use port 8085" in source
    assert "AI-Decision-Intelligence-Layer will not use it" in source
    assert "--port \"${AIRFLOW_PORT}\"" in source
    assert "--port 8080" not in source


def test_start_script_sets_required_execution_api_configuration() -> None:
    source = read(START_SCRIPT)

    assert 'AIRFLOW_BASE_URL="http://${AIRFLOW_HOST}:${AIRFLOW_PORT}"' in source
    assert 'AIRFLOW_EXECUTION_URL="${AIRFLOW_BASE_URL}/execution/"' in source
    assert 'export AIRFLOW__API__BASE_URL="${AIRFLOW_BASE_URL}"' in source
    assert (
        'export AIRFLOW__CORE__EXECUTION_API_SERVER_URL="${AIRFLOW_EXECUTION_URL}"'
        in source
    )


def test_start_script_runs_all_required_airflow_components() -> None:
    source = read(START_SCRIPT)

    assert 'nohup "${AIRFLOW_BIN}" scheduler' in source
    assert 'nohup "${AIRFLOW_BIN}" dag-processor' in source
    assert 'nohup "${AIRFLOW_BIN}" triggerer' in source
    assert 'nohup "${AIRFLOW_BIN}" api-server' in source

    assert "/tmp/project5-airflow-scheduler.pid" in source
    assert "/tmp/project5-airflow-dag-processor.pid" in source
    assert "/tmp/project5-airflow-triggerer.pid" in source
    assert "/tmp/project5-airflow-api.pid" in source


def test_start_script_validates_health_and_dag_location() -> None:
    source = read(START_SCRIPT)

    assert "api/v2/monitor/health" in source
    assert "metadatabase" in source
    assert "scheduler" in source
    assert "triggerer" in source
    assert "dag_processor" in source
    assert 'DAGS_FOLDER="${REPO_ROOT}/dags"' in source
    assert 'if [[ ! -f "${DAGS_FOLDER}/project5_local_rag_pipeline.py" ]]' in source


def test_stop_script_stops_all_project5_airflow_components() -> None:
    source = read(STOP_SCRIPT)

    assert "/tmp/project5-airflow-api.pid" in source
    assert "/tmp/project5-airflow-scheduler.pid" in source
    assert "/tmp/project5-airflow-dag-processor.pid" in source
    assert "/tmp/project5-airflow-triggerer.pid" in source
    assert "No AI-Decision-Intelligence-Layer Airflow processes found" in source
    assert "No listener on 8085 or 8080" in source
    assert ".venv-airflow" in source

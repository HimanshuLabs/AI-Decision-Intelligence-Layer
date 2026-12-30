"""AI-Decision-Intelligence-Layer local RAG pipeline Airflow DAG.

This DAG is intentionally thin orchestration glue. It delegates every stage to
scripts/run_local_pipeline.py so Airflow schedules known-good local operator
commands instead of reimplementing AI-Decision-Intelligence-Layer business logic.

Each task executes the AI-Decision-Intelligence-Layer application runtime from .venv.

The last task, the status check, runs also when an earlier task failed, and then
fails itself: Airflow judges a run by its last task, so a check that passed would
turn a failed run into a successful one.
"""

from __future__ import annotations

import os
import shlex
from datetime import datetime, timedelta
from itertools import pairwise
from pathlib import Path

from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG

DAG_ID = "project5_local_rag_pipeline"

REPO_ROOT = Path(
    os.environ.get(
        "PROJECT5_REPO_ROOT",
        Path(__file__).resolve().parents[1],
    ),
)

APP_PYTHON_RELATIVE = ".venv/bin/python"
PIPELINE_SCRIPT_RELATIVE = "scripts/run_local_pipeline.py"

APP_PYTHON = REPO_ROOT / APP_PYTHON_RELATIVE
PIPELINE_SCRIPT = REPO_ROOT / PIPELINE_SCRIPT_RELATIVE

DEFAULT_ARGS = {
    "owner": "project5",
    "depends_on_past": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=2),
}

STAGES = [
    ("preflight_environment", "preflight"),
    ("extract_sources", "extract"),
    ("generate_documents", "generate"),
    ("validate_documents", "validate"),
    ("chunk_documents", "chunk"),
    ("incremental_index", "index"),
    ("run_rag_evaluation", "evaluate"),
    ("evaluate_alerts", "alerts"),
    ("emit_pipeline_status", "status"),
]


def pipeline_command(stage: str) -> str:
    """Build a shell-safe local pipeline command for one stage."""
    return " ".join(
        [
            "set -euo pipefail;",
            "cd",
            shlex.quote(str(REPO_ROOT)) + ";",
            shlex.quote(str(APP_PYTHON)),
            shlex.quote(str(PIPELINE_SCRIPT)),
            "--repo-root",
            shlex.quote(str(REPO_ROOT)),
            "--mode",
            "sample",
            "--stage",
            shlex.quote(stage),
            "--pretty",
        ],
    )


# Every task before the last one runs only after the one before it, so the last of
# them has a return value only when all of them succeeded.
FAIL_AFTER_A_FAILED_STAGE = (
    "{% if ti.xcom_pull(task_ids='" + STAGES[-2][0] + "') is none %}"
    " echo 'An earlier stage failed; this check ran on what it left behind.' >&2; exit 1;"
    "{% endif %}"
)


def task_options(stage: str) -> dict[str, object]:
    """Return what the status check has and no other task: it always runs, once."""
    if stage != "status":
        return {"bash_command": pipeline_command(stage)}
    return {
        "bash_command": pipeline_command(stage) + ";" + FAIL_AFTER_A_FAILED_STAGE,
        "trigger_rule": "all_done",
        "retries": 0,
    }


with DAG(
    dag_id=DAG_ID,
    description="Local-first AI-Decision-Intelligence-Layer RAG artifact pipeline orchestration.",
    default_args=DEFAULT_ARGS,
    start_date=datetime(2026, 6, 19),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    tags=["project5", "rag", "local-first", "decision-intelligence"],
) as dag:
    tasks = [
        BashOperator(
            task_id=task_id,
            cwd=str(REPO_ROOT),
            append_env=True,
            **task_options(stage),
        )
        for task_id, stage in STAGES
    ]

    for upstream, downstream in pairwise(tasks):
        upstream >> downstream

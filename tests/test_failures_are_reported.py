"""Tests for failures the local scripts passed over.

A lost index was replaced by a part of it, a failed pipeline run skipped its
status check, the smoke check read a key the API does not send, secrets below
the top folder went into the Docker context, and the stop script took its own
search for an Airflow process.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from project5_ai.api.schemas import AnswerResponse
from test_run_local_pipeline_script import build_args

REPO_ROOT = Path(__file__).resolve().parents[1]
PIPELINE_SUMMARY = "source_extract_summary.json"


def load_script(name: str) -> ModuleType:
    path = REPO_ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"{name}_failures", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


# A lost index


def chunk(record_id: str, text: str) -> dict[str, Any]:
    return {
        "chunk_id": f"chunk_{record_id}_0000",
        "chunk_hash": f"hash_{text}",
        "text": f"event {text}",
        "word_count": 2,
        "metadata": {
            "parent_document_id": f"doc_{record_id}",
            "source_id": "project1.events",
            "domain_tag": "streaming_events",
            "schema_version": "v1",
            "source_project": "project1",
            "source_system": "local_file",
            "source_entity": "events_sample",
            "source_record_id": record_id,
            "source_document_hash": f"doc_hash_{text}",
            "content_hash": f"content_{text}",
            "event_timestamp": "2026-06-18T10:00:00+00:00",
            "ingestion_timestamp": "2026-06-18T10:00:01+00:00",
        },
    }


def index(root: Path, *chunks: dict[str, Any]) -> subprocess.CompletedProcess[str]:
    chunks_path = root / "chunks.jsonl"
    chunks_path.write_text("".join(json.dumps(item) + "\n" for item in chunks), encoding="utf-8")
    command = [
        sys.executable, "scripts/incremental_index.py", "--chunks", str(chunks_path),
        "--index-dir", str(root / "vector_index"), "--state-dir", str(root / "state"),
    ]  # fmt: skip
    return subprocess.run(command, cwd=REPO_ROOT, check=False, capture_output=True, text=True)


ONE, TWO, THREE = chunk("1", "one"), chunk("2", "two"), chunk("3", "three")


def test_a_lost_index_is_not_replaced_by_a_part_of_it(tmp_path: Path) -> None:
    assert index(tmp_path, ONE, TWO, THREE).returncode == 0
    state = (tmp_path / "state" / "watermarks.json").read_bytes()
    shutil.rmtree(tmp_path / "vector_index")

    refused = index(tmp_path, THREE)

    assert refused.returncode == 1
    assert "the index is missing" in refused.stderr
    assert "names 3 indexed entries" in refused.stderr
    assert "lacks 2 of them" in refused.stderr
    assert (tmp_path / "state" / "watermarks.json").read_bytes() == state
    assert not (tmp_path / "vector_index" / "manifest.json").exists()


def test_a_lost_index_is_built_again_from_an_input_that_covers_it(tmp_path: Path) -> None:
    assert index(tmp_path, ONE, TWO).returncode == 0
    shutil.rmtree(tmp_path / "vector_index")

    result = index(tmp_path, ONE, TWO, THREE)

    assert result.returncode == 0, result.stderr
    assert "vector_count=3" in result.stdout


def test_a_part_of_the_input_is_no_problem_while_the_index_is_there(tmp_path: Path) -> None:
    assert index(tmp_path, ONE, TWO).returncode == 0

    result = index(tmp_path, TWO)

    assert result.returncode == 0, result.stderr
    assert "vector_count=2" in result.stdout


# The status check after a failed stage


def run_with_failures(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, failing: set[str], stage: str = "all"
) -> dict[str, Any]:
    module = load_script("run_local_pipeline")
    commands = module.build_stage_commands(build_args(repo_root=tmp_path))
    names = {tuple(command): name for name, command in commands.items()}

    def fake_run(command: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        code = 1 if names[tuple(command)] in failing else 0
        return subprocess.CompletedProcess(command, code, stdout="", stderr="")

    monkeypatch.setattr(module.subprocess, "run", fake_run)
    return module.run_pipeline(build_args(repo_root=tmp_path, stage=stage))


@pytest.mark.parametrize(
    ("failing", "ran"),
    [
        ({"index"}, "preflight extract generate validate chunk index status"),
        ({"index", "status"}, "preflight extract generate validate chunk index status"),
        ({"alerts"}, "preflight extract generate validate chunk index evaluate alerts status"),
        ({"status"}, "preflight extract generate validate chunk index evaluate alerts status"),
        ({"preflight"}, "preflight"),
    ],
)
def test_the_status_check_runs_after_a_failure_and_the_run_stays_failed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, failing: set[str], ran: str
) -> None:
    report = run_with_failures(monkeypatch, tmp_path, failing)

    assert [stage["name"] for stage in report["stages"]] == ran.split()
    assert report["status"] == "failed"
    assert report["failed_stage_count"] == len(failing)


def test_a_single_stage_that_fails_runs_nothing_else(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    report = run_with_failures(monkeypatch, tmp_path, {"index"}, stage="index")

    assert [stage["name"] for stage in report["stages"]] == ["index"]


def dag_functions() -> dict[str, Any]:
    """Return the names of the DAG file that need no Airflow."""
    path = REPO_ROOT / "dags" / "project5_local_rag_pipeline.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    tree.body = [
        node
        for node in tree.body
        if not isinstance(node, ast.With)
        and not (isinstance(node, ast.ImportFrom) and (node.module or "").startswith("airflow"))
    ]
    namespace: dict[str, Any] = {"__file__": str(path)}
    exec(compile(tree, str(path), "exec"), namespace)  # noqa: S102
    return namespace


def test_the_dag_status_task_always_runs_and_keeps_an_earlier_failure() -> None:
    dag = dag_functions()
    status = dag["task_options"]("status")

    assert status["trigger_rule"] == "all_done"
    assert status["retries"] == 0
    assert "--stage status" in status["bash_command"]
    assert "ti.xcom_pull(task_ids='evaluate_alerts') is none" in status["bash_command"]
    assert "exit 1" in status["bash_command"]
    for _task_id, stage in dag["STAGES"][:-1]:
        assert set(dag["task_options"](stage)) == {"bash_command"}


# The smoke check


def test_the_smoke_check_reads_the_provider_key_the_api_sends() -> None:
    assert "provider_name" in AnswerResponse.model_fields
    assert "provider" not in AnswerResponse.model_fields


METRICS_WITHOUT_A_REQUEST = (
    "# HELP project5_retrieval_requests_total Requests.\n"
    "# TYPE project5_retrieval_requests_total counter\n"
    "# HELP project5_answer_requests_total Requests.\n"
    "# TYPE project5_answer_requests_total counter\n"
)
METRICS_AFTER = METRICS_WITHOUT_A_REQUEST + (
    'project5_retrieval_requests_total{mode="hybrid",status="ok"} 3.0\n'
    'project5_retrieval_requests_total{mode="vector",status="ok"} 1.0\n'
    'project5_answer_requests_total{provider="mock",status="ok"} 2.0\n'
    'project5_answer_requests_total_other{a="b"} 50.0\n'
)


@pytest.mark.parametrize(
    ("body", "baseline", "ok"),
    [
        (METRICS_AFTER, {}, True),
        (METRICS_AFTER, {"project5_retrieval_requests_total": 3.0}, True),
        (METRICS_AFTER, {"project5_answer_requests_total": 2.0}, False),
        (METRICS_WITHOUT_A_REQUEST, {}, False),
    ],
)
def test_the_smoke_check_wants_the_counters_to_rise(
    body: str, baseline: dict[str, float], ok: bool
) -> None:
    module = load_script("smoke_api")
    response = module.HttpResponse(200, {"content-type": "text/plain; version=0.0.4"}, body)

    assert module.counter_total(METRICS_AFTER, "project5_retrieval_requests_total") == 4.0
    assert module.validate_metrics_after_requests(response, baseline)[0] is ok


# The Docker context


@pytest.mark.parametrize(
    "pattern",
    [
        ".env", ".env.*", "*secret*", "*credential*", "*token*", "*api_key*", "*apikey*",
        "id_rsa", "id_ed25519", "*.log", "*.db", "*.sqlite", "*.sqlite3",
    ],
)  # fmt: skip
def test_secrets_and_databases_stay_out_of_the_image_at_any_depth(pattern: str) -> None:
    lines = (REPO_ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()

    assert f"**/{pattern}" in lines
    assert lines.index("!.env.example") > lines.index("**/.env.*")


# Airflow


def test_the_database_is_prepared_before_the_first_component_starts() -> None:
    script = (REPO_ROOT / "scripts" / "start_airflow_local.sh").read_text(encoding="utf-8")

    assert script.index("export AIRFLOW__CORE__EXECUTION_API_SERVER_URL") < script.index(
        '"${AIRFLOW_BIN}" db migrate'
    )
    assert script.index('"${AIRFLOW_BIN}" db migrate') < script.index("setsid nohup")


def test_the_stop_script_finds_an_airflow_process_and_not_its_own_search(tmp_path: Path) -> None:
    script = (REPO_ROOT / "scripts" / "stop_airflow_local.sh").read_text(encoding="utf-8")
    match = re.search(r'remaining_pids="\$\(\n(?P<search>.*?)\n\)"', script, re.DOTALL)
    assert match is not None
    search = ["bash", "-c", match["search"]]
    environment = {**os.environ, "REPO_ROOT": str(tmp_path)}

    def found() -> list[str]:
        result = subprocess.run(
            search, env=environment, check=True, capture_output=True, text=True
        )
        return result.stdout.split()

    assert found() == []

    program = tmp_path / ".venv-airflow" / "bin" / "airflow"
    program.parent.mkdir(parents=True)
    program.write_text("#!/usr/bin/env bash\nread -r _\n", encoding="utf-8")
    program.chmod(0o755)
    process = subprocess.Popen(["bash", str(program)], stdin=subprocess.PIPE)
    try:
        deadline = time.monotonic() + 5
        while found() != [str(process.pid)] and time.monotonic() < deadline:
            time.sleep(0.05)
        assert found() == [str(process.pid)]
    finally:
        process.communicate()

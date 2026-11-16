"""Tests for the local RAG pipeline runner script."""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

SCRIPT_PATH = Path("scripts/run_local_pipeline.py")


def load_script_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("run_local_pipeline_script", SCRIPT_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError("Unable to load run_local_pipeline.py module.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def build_args(
    *,
    repo_root: Path,
    stage: str = "all",
    dry_run: bool = False,
) -> argparse.Namespace:
    return argparse.Namespace(
        repo_root=repo_root,
        mode="sample",
        stage=stage,
        collection_name="project5_local",
        index_version="local-index-v001",
        dimension=64,
        delete_missing=False,
        dry_run=dry_run,
        pretty=False,
    )


def test_dry_run_reports_full_pipeline_commands_without_execution(tmp_path: Path) -> None:
    module = load_script_module()

    report = module.run_pipeline(build_args(repo_root=tmp_path, dry_run=True))

    assert report["status"] == "planned"
    assert report["dry_run"] is True
    assert report["stage"] == "all"
    assert report["stage_count"] == 10
    assert report["failed_stage_count"] == 0

    stage_names = [stage["name"] for stage in report["stages"]]
    assert stage_names == [
        "preflight",
        "extract",
        "generate",
        "validate",
        "chunk",
        "embed",
        "index",
        "evaluate",
        "alerts",
        "status",
    ]

    assert all(stage["status"] == "planned" for stage in report["stages"])
    assert all(stage["skipped"] is True for stage in report["stages"])

    commands = {stage["name"]: stage["command"] for stage in report["stages"]}
    assert "-c" in commands["preflight"]
    assert "scripts/extract_sources.py" in commands["extract"]
    assert "scripts/generate_documents.py" in commands["generate"]
    assert "scripts/validate_documents.py" in commands["validate"]
    assert "scripts/chunk_documents.py" in commands["chunk"]
    assert "scripts/embed_chunks.py" in commands["embed"]
    assert "scripts/incremental_index.py" in commands["index"]
    assert "scripts/run_rag_evaluation.py" in commands["evaluate"]
    assert "scripts/evaluate_alerts.py" in commands["alerts"]
    assert "scripts/check_pipeline_status.py" in commands["status"]


def test_single_stage_selection_runs_only_requested_stage(tmp_path: Path) -> None:
    module = load_script_module()

    report = module.run_pipeline(
        build_args(repo_root=tmp_path, stage="status", dry_run=True),
    )

    assert report["status"] == "planned"
    assert report["stage"] == "status"
    assert report["stage_count"] == 1
    assert report["stages"][0]["name"] == "status"


def test_pipeline_stops_after_first_failed_stage(
    monkeypatch: Any,
    tmp_path: Path,
) -> None:
    module = load_script_module()
    calls: list[list[str]] = []

    def fake_subprocess_run(command: list[str], **_kwargs: Any) -> Any:
        calls.append(command)

        class Result:
            returncode = 1
            stdout = "bad output"
            stderr = "stage failed"

        return Result()

    monkeypatch.setattr(module.subprocess, "run", fake_subprocess_run)

    report = module.run_pipeline(build_args(repo_root=tmp_path))

    assert report["status"] == "failed"
    assert report["failed_stage_count"] == 1
    assert report["stage_count"] == 1
    assert report["stages"][0]["name"] == "preflight"
    assert report["stages"][0]["returncode"] == 1
    assert report["stages"][0]["stderr_tail"] == ["stage failed"]
    assert len(calls) == 1


def test_pipeline_records_successful_stage_output(
    monkeypatch: Any,
    tmp_path: Path,
) -> None:
    module = load_script_module()

    def fake_subprocess_run(command: list[str], **_kwargs: Any) -> Any:
        class Result:
            returncode = 0
            stdout = "line one\nline two\n"
            stderr = ""

        return Result()

    monkeypatch.setattr(module.subprocess, "run", fake_subprocess_run)

    report = module.run_pipeline(
        build_args(repo_root=tmp_path, stage="extract"),
    )

    assert report["status"] == "ok"
    assert report["failed_stage_count"] == 0
    assert report["stage_count"] == 1
    assert report["stages"][0]["name"] == "extract"
    assert report["stages"][0]["status"] == "ok"
    assert report["stages"][0]["stdout_tail"] == ["line one", "line two"]


def test_main_returns_nonzero_for_failed_pipeline(
    monkeypatch: Any,
    capsys: Any,
    tmp_path: Path,
) -> None:
    module = load_script_module()

    monkeypatch.setattr(
        module,
        "parse_args",
        lambda: build_args(repo_root=tmp_path),
    )
    monkeypatch.setattr(
        module,
        "run_pipeline",
        lambda _args: {
            "status": "failed",
            "repo_root": str(tmp_path),
            "mode": "sample",
            "stage": "all",
            "dry_run": False,
            "stage_count": 1,
            "failed_stage_count": 1,
            "stages": [],
        },
    )

    exit_code = module.main()

    assert exit_code == 1
    assert '"status": "failed"' in capsys.readouterr().out

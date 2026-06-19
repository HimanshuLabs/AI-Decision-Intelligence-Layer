"""Tests for the local pipeline status script."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_PATH = Path("scripts/check_pipeline_status.py")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, sort_keys=True) + "\n")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")


def build_complete_runtime_artifacts(repo_root: Path) -> None:
    generated = repo_root / "data" / "generated"

    rows = [
        {"id": "one", "text": "first"},
        {"id": "two", "text": "second"},
    ]

    write_jsonl(generated / "source_extracts.jsonl", rows)
    write_jsonl(generated / "documents.jsonl", rows)
    write_jsonl(generated / "documents_validated.jsonl", rows)
    write_jsonl(generated / "chunks.jsonl", rows)
    write_jsonl(generated / "embeddings.jsonl", rows)

    index_dir = generated / "vector_index"
    index_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(index_dir / "documents.jsonl", rows)
    np.save(index_dir / "vectors.npy", np.ones((2, 64)))

    write_json(
        index_dir / "manifest.json",
        {
            "backend_name": "local_numpy",
            "collection_name": "project5_local",
            "dimension": 64,
            "files": {
                "documents": "documents.jsonl",
                "vectors": "vectors.npy",
            },
            "index_version": "local-index-v001",
            "source_input": "data/generated/chunks.jsonl",
            "updated_at": "2026-06-19T00:00:00+00:00",
            "upserted_count": 2,
            "skipped_count": 0,
            "vector_count": 2,
        },
    )

    write_json(
        generated / "state" / "watermarks.json",
        {
            "collection_name": "project5_local",
            "documents": {
                "one": {"source_project": "project1"},
                "two": {"source_project": "project1"},
            },
            "high_watermarks": {
                "project1.local_file.events_sample": "2026-06-19T00:00:00+00:00",
            },
            "index_version": "local-index-v001",
            "schema_version": "index_watermark_state_v001",
        },
    )


def run_status_script(repo_root: Path, *extra_args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--repo-root",
            str(repo_root),
            *extra_args,
        ],
        check=False,
        capture_output=True,
        text=True,
    )


def test_pipeline_status_script_reports_ok_for_complete_runtime_artifacts(
    tmp_path: Path,
) -> None:
    build_complete_runtime_artifacts(tmp_path)

    result = run_status_script(tmp_path)

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)

    assert payload["status"] == "ok"
    assert payload["required_artifact_count"] == 7
    assert payload["failed_required_artifact_count"] == 0
    assert payload["optional_warning_count"] == 1

    artifact_by_name = {artifact["name"]: artifact for artifact in payload["artifacts"]}
    assert artifact_by_name["source_extracts"]["line_count"] == 2
    assert artifact_by_name["documents"]["line_count"] == 2
    assert artifact_by_name["embeddings"]["line_count"] == 2
    assert artifact_by_name["vector_index"]["details"]["vector_count"] == 2
    assert artifact_by_name["vector_index"]["details"]["dimension"] == 64
    assert artifact_by_name["watermarks"]["details"]["indexed_document_count"] == 2
    assert artifact_by_name["alert_events"]["status"] == "missing"


def test_pipeline_status_script_returns_nonzero_for_missing_required_artifact(
    tmp_path: Path,
) -> None:
    build_complete_runtime_artifacts(tmp_path)
    (tmp_path / "data" / "generated" / "chunks.jsonl").unlink()

    result = run_status_script(tmp_path)

    assert result.returncode == 1
    payload = json.loads(result.stdout)

    assert payload["status"] == "degraded"
    assert payload["failed_required_artifact_count"] == 1

    artifact_by_name = {artifact["name"]: artifact for artifact in payload["artifacts"]}
    assert artifact_by_name["chunks"]["status"] == "missing"


def test_pipeline_status_script_can_allow_degraded_exit_code(
    tmp_path: Path,
) -> None:
    build_complete_runtime_artifacts(tmp_path)
    (tmp_path / "data" / "generated" / "embeddings.jsonl").unlink()

    result = run_status_script(tmp_path, "--allow-degraded")

    assert result.returncode == 0
    assert json.loads(result.stdout)["status"] == "degraded"


def test_pipeline_status_script_rejects_invalid_jsonl(
    tmp_path: Path,
) -> None:
    build_complete_runtime_artifacts(tmp_path)
    chunks_path = tmp_path / "data" / "generated" / "chunks.jsonl"
    chunks_path.write_text("{not valid json}\n", encoding="utf-8")

    result = run_status_script(tmp_path)

    assert result.returncode == 1
    payload = json.loads(result.stdout)

    artifact_by_name = {artifact["name"]: artifact for artifact in payload["artifacts"]}
    assert payload["status"] == "degraded"
    assert artifact_by_name["chunks"]["status"] == "invalid"
    assert "invalid JSON" in artifact_by_name["chunks"]["error"]


def test_pipeline_status_script_rejects_vector_index_count_mismatch(
    tmp_path: Path,
) -> None:
    build_complete_runtime_artifacts(tmp_path)
    manifest_path = tmp_path / "data" / "generated" / "vector_index" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["vector_count"] = 99
    write_json(manifest_path, manifest)

    result = run_status_script(tmp_path)

    assert result.returncode == 1
    payload = json.loads(result.stdout)

    artifact_by_name = {artifact["name"]: artifact for artifact in payload["artifacts"]}
    assert payload["status"] == "degraded"
    assert artifact_by_name["vector_index"]["status"] == "invalid"
    assert "manifest vector_count=99" in artifact_by_name["vector_index"]["error"]

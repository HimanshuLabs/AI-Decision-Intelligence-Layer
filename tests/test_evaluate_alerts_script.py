"""Tests for the local alert evaluation script."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "evaluate_alerts.py"


def write_manifest(
    manifest_path: Path,
    *,
    updated_at: str,
    vector_count: int = 2,
) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(
            {
                "backend_name": "local_numpy",
                "collection_name": "project5_local",
                "index_version": "local-index-v001",
                "updated_at": updated_at,
                "vector_count": vector_count,
            }
        ),
        encoding="utf-8",
    )


def run_script(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT_PATH), *args],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )


def load_summary(stdout: str) -> dict:
    return json.loads(stdout)


def test_evaluate_alerts_script_dry_run_reports_triggered_stale_index(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "vector_index" / "manifest.json"
    output_path = tmp_path / "alerts" / "alert_events.jsonl"
    write_manifest(manifest_path, updated_at="2026-06-18T00:00:00+00:00")

    result = run_script(
        "--manifest-path",
        str(manifest_path),
        "--output-path",
        str(output_path),
        "--observed-at",
        "2026-06-19T14:00:00+00:00",
        "--dry-run",
    )

    assert result.returncode == 0, result.stderr
    summary = load_summary(result.stdout)

    assert summary["status"] == "ok"
    assert summary["dry_run"] is True
    assert summary["snapshot"]["observations"] == {
        "project5_index_age_seconds": 136800.0
    }
    assert summary["run"]["triggered_count"] == 2
    assert summary["run"]["written_count"] == 2
    assert not output_path.exists()


def test_evaluate_alerts_script_writes_jsonl_events_when_not_dry_run(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "vector_index" / "manifest.json"
    output_path = tmp_path / "alerts" / "alert_events.jsonl"
    write_manifest(manifest_path, updated_at="2026-06-18T00:00:00+00:00")

    result = run_script(
        "--manifest-path",
        str(manifest_path),
        "--output-path",
        str(output_path),
        "--observed-at",
        "2026-06-19T14:00:00+00:00",
    )

    assert result.returncode == 0, result.stderr
    summary = load_summary(result.stdout)
    lines = output_path.read_text(encoding="utf-8").splitlines()

    assert summary["run"]["triggered_count"] == 2
    assert summary["run"]["written_count"] == 2
    assert len(lines) == 2
    assert {json.loads(line)["alert_type"] for line in lines} == {"stale_index"}


def test_evaluate_alerts_script_reports_no_alerts_for_fresh_index(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "vector_index" / "manifest.json"
    output_path = tmp_path / "alerts" / "alert_events.jsonl"
    write_manifest(manifest_path, updated_at="2026-06-19T13:59:00+00:00")

    result = run_script(
        "--manifest-path",
        str(manifest_path),
        "--output-path",
        str(output_path),
        "--observed-at",
        "2026-06-19T14:00:00+00:00",
    )

    assert result.returncode == 0, result.stderr
    summary = load_summary(result.stdout)

    assert summary["snapshot"]["observations"] == {
        "project5_index_age_seconds": 60.0
    }
    assert summary["run"]["triggered_count"] == 0
    assert summary["run"]["written_count"] == 0


def test_evaluate_alerts_script_handles_missing_manifest_without_alerts(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "vector_index" / "missing-manifest.json"
    output_path = tmp_path / "alerts" / "alert_events.jsonl"

    result = run_script(
        "--manifest-path",
        str(manifest_path),
        "--output-path",
        str(output_path),
        "--observed-at",
        "2026-06-19T14:00:00+00:00",
    )

    assert result.returncode == 0, result.stderr
    summary = load_summary(result.stdout)

    assert summary["snapshot"]["observations"] == {}
    assert summary["snapshot"]["details"]["manifest_found"] is False
    assert summary["run"]["evaluated_count"] == 0
    assert summary["run"]["triggered_count"] == 0
    assert summary["run"]["written_count"] == 0


def test_evaluate_alerts_script_rejects_naive_observed_at(tmp_path: Path) -> None:
    manifest_path = tmp_path / "vector_index" / "manifest.json"
    output_path = tmp_path / "alerts" / "alert_events.jsonl"
    write_manifest(manifest_path, updated_at="2026-06-18T00:00:00+00:00")

    result = run_script(
        "--manifest-path",
        str(manifest_path),
        "--output-path",
        str(output_path),
        "--observed-at",
        "2026-06-19T14:00:00",
    )

    assert result.returncode == 2
    assert "observed-at must be timezone-aware" in result.stderr


def test_evaluate_alerts_script_help_lists_local_only_arguments() -> None:
    result = run_script("--help")

    assert result.returncode == 0
    assert "--manifest-path" in result.stdout
    assert "--output-path" in result.stdout
    assert "--dry-run" in result.stdout

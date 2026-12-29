"""Tests for how alerts are reported: by the alert script, by the status check
and by the request totals of the dashboard."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from test_check_pipeline_status_script import build_complete_runtime_artifacts

REPO_ROOT = Path(__file__).resolve().parents[1]
INDEX_WRITTEN = "2026-06-19T00:00:00+00:00"
DASHBOARD = REPO_ROOT / "monitoring/grafana/dashboards/project5-api-observability.json"


def run(script: str, *args: object) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / script), *map(str, args)],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )


def evaluate(root: Path, observed_at: str, *args: str) -> subprocess.CompletedProcess[str]:
    generated = root / "data/generated"
    return run(
        "evaluate_alerts.py",
        "--manifest-path",
        generated / "vector_index/manifest.json",
        "--output-path",
        generated / "alerts/alert_events.jsonl",
        "--observed-at",
        observed_at,
        *args,
    )


def status(root: Path) -> tuple[int, dict[str, Any], dict[str, Any]]:
    result = run("check_pipeline_status.py", "--repo-root", root)
    payload = json.loads(result.stdout)
    alerts = next(item for item in payload["artifacts"] if item["name"] == "alert_events")
    return result.returncode, payload, alerts


@pytest.mark.parametrize(
    ("observed_at", "highest", "codes"),
    [
        ("2026-06-19T00:10:00+00:00", None, (0, 0, 0)),
        ("2026-06-19T02:00:00+00:00", "warning", (0, 1, 0)),
        ("2026-06-21T00:00:00+00:00", "critical", (0, 1, 1)),
    ],
)
def test_the_exit_code_follows_the_alerts_only_when_asked(
    tmp_path: Path, observed_at: str, highest: str | None, codes: tuple[int, int, int]
) -> None:
    build_complete_runtime_artifacts(tmp_path)

    results = [
        evaluate(tmp_path, observed_at, *options)
        for options in ((), ("--fail-on", "warning"), ("--fail-on", "critical"))
    ]

    assert tuple(result.returncode for result in results) == codes
    assert {json.loads(result.stdout)["highest_severity"] for result in results} == {highest}


def test_a_failing_exit_code_does_not_lose_the_alert(tmp_path: Path) -> None:
    build_complete_runtime_artifacts(tmp_path)

    assert evaluate(tmp_path, "2026-06-21T00:00:00+00:00", "--fail-on", "critical").returncode == 1

    written = tmp_path / "data/generated/alerts/alert_events.jsonl"
    assert len(written.read_text(encoding="utf-8").splitlines()) == 2


def test_a_missing_index_is_an_error_only_when_alerts_decide_the_exit_code(tmp_path: Path) -> None:
    assert evaluate(tmp_path, INDEX_WRITTEN).returncode == 0

    asked = evaluate(tmp_path, INDEX_WRITTEN, "--fail-on", "critical")
    assert asked.returncode == 2
    assert "no index manifest found" in asked.stderr


def test_the_status_check_reports_no_alert_and_a_critical_alert_differently(tmp_path: Path) -> None:
    build_complete_runtime_artifacts(tmp_path)

    code, quiet, _ = status(tmp_path)
    assert (code, quiet["alerts_since_index_write"], quiet["highest_alert_severity"]) == (
        0,
        0,
        None,
    )

    evaluate(tmp_path, "2026-06-21T00:00:00+00:00")
    code, loud, alerts = status(tmp_path)
    assert (code, loud["alerts_since_index_write"], loud["highest_alert_severity"]) == (
        0,
        2,
        "critical",
    )
    assert loud["status"] == "ok"
    assert alerts["line_count"] == 2


def test_alerts_about_an_index_written_since_are_not_counted(tmp_path: Path) -> None:
    build_complete_runtime_artifacts(tmp_path)
    evaluate(tmp_path, "2026-06-21T00:00:00+00:00")
    manifest = tmp_path / "data/generated/vector_index/manifest.json"
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    manifest.write_text(json.dumps({**payload, "updated_at": "2026-06-22T00:00:00+00:00"}))

    _, after, alerts = status(tmp_path)

    assert (after["alerts_since_index_write"], after["highest_alert_severity"]) == (0, None)
    assert alerts["line_count"] == 2


def test_every_alert_counts_when_the_index_cannot_be_read(tmp_path: Path) -> None:
    build_complete_runtime_artifacts(tmp_path)
    evaluate(tmp_path, "2026-06-21T00:00:00+00:00")
    (tmp_path / "data/generated/vector_index/manifest.json").unlink()

    code, payload, _ = status(tmp_path)

    assert code == 1
    assert (payload["alerts_since_index_write"], payload["highest_alert_severity"]) == (
        2,
        "critical",
    )


@pytest.mark.parametrize(
    "event",
    [
        {},
        {"severity": "high", "status": "open", "created_at": INDEX_WRITTEN},
        {"severity": "critical", "status": "open", "created_at": "2026-06-21T00:00:00"},
        {"severity": "critical", "status": "open", "created_at": 5},
    ],
)
def test_a_line_that_is_no_alert_event_is_reported(tmp_path: Path, event: dict[str, Any]) -> None:
    build_complete_runtime_artifacts(tmp_path)
    path = tmp_path / "data/generated/alerts/alert_events.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(event) + "\n", encoding="utf-8")

    code, payload, alerts = status(tmp_path)

    assert (code, payload["optional_warning_count"]) == (0, 1)
    assert alerts["status"] == "invalid"
    assert "line 1 is not an alert event" in alerts["error"]


def test_a_resolved_alert_is_not_counted(tmp_path: Path) -> None:
    build_complete_runtime_artifacts(tmp_path)
    path = tmp_path / "data/generated/alerts/alert_events.jsonl"
    path.parent.mkdir(parents=True)
    event = {"severity": "critical", "created_at": "2026-06-21T00:00:00+00:00"}
    lines = [json.dumps({**event, "status": state}) for state in ("resolved", "acknowledged")]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    assert status(tmp_path)[1]["alerts_since_index_write"] == 1


def test_the_pipeline_does_not_stop_on_an_alert() -> None:
    text = (REPO_ROOT / "scripts/run_local_pipeline.py").read_text(encoding="utf-8")

    assert "scripts/evaluate_alerts.py" in text
    assert "--fail-on" not in text


def test_the_request_totals_count_the_growth_in_the_range() -> None:
    # The highest value of a counter is the total since the start of the API.
    panels = json.loads(DASHBOARD.read_text(encoding="utf-8"))["panels"]
    totals = {
        panel["title"]: panel["targets"][0]["expr"]
        for panel in panels
        if panel["title"].endswith("in selected range")
    }

    assert totals == {
        "Retrieval requests in selected range": (
            "sum(increase(project5_retrieval_requests_total[$__range])) or vector(0)"
        ),
        "Answer requests in selected range": (
            "sum(increase(project5_answer_requests_total[$__range])) or vector(0)"
        ),
    }
    assert "max_over_time" not in DASHBOARD.read_text(encoding="utf-8")

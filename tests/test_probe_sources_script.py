"""Tests for the local source availability probe script."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType

from project5_ai.sources.probes import (
    ProbeStatus,
    available_result,
    build_probe_report,
    unavailable_result,
)


def load_probe_sources_module() -> ModuleType:
    """Load scripts/probe_sources.py as an importable module."""
    script_path = Path("scripts/probe_sources.py")
    spec = importlib.util.spec_from_file_location("probe_sources", script_path)
    assert spec is not None
    assert spec.loader is not None

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def create_minimal_repo_layout(repo_root: Path) -> None:
    """Create only the files/directories required by default path probes."""
    (repo_root / "contracts").mkdir(parents=True)
    (repo_root / "data" / "sample").mkdir(parents=True)
    (repo_root / "data" / "generated").mkdir(parents=True)

    (repo_root / "contracts" / "project1_sources.yaml").write_text(
        "sources: []\n",
        encoding="utf-8",
    )
    (repo_root / "contracts" / "project2_project3_sources.yaml").write_text(
        "sources: []\n",
        encoding="utf-8",
    )
    (repo_root / "contracts" / "project4_sources.yaml").write_text(
        "sources: []\n",
        encoding="utf-8",
    )


def test_probe_result_to_dict_preserves_fields() -> None:
    module = load_probe_sources_module()
    result = available_result(
        source_id="project1.postgres.user_features",
        message="Source is available.",
        checked_value="127.0.0.1:5433",
        details={"port": 5433},
    )

    payload = module.probe_result_to_dict(result)

    assert payload == {
        "source_id": "project1.postgres.user_features",
        "status": "available",
        "message": "Source is available.",
        "checked_value": "127.0.0.1:5433",
        "is_available": True,
        "is_usable_for_ingestion": True,
        "details": {"port": 5433},
    }


def test_probe_report_to_dict_summarizes_counts() -> None:
    module = load_probe_sources_module()
    report = build_probe_report(
        [
            available_result(
                source_id="project1.postgres.user_features",
                message="Source is available.",
            ),
            unavailable_result(
                source_id="project2_project3.postgres.warehouse",
                message="Source is unavailable.",
            ),
        ]
    )

    payload = module.probe_report_to_dict(report)

    assert payload["summary"] == {
        "total_count": 2,
        "available_count": 1,
        "unavailable_count": 1,
        "unverified_count": 0,
        "error_count": 0,
        "can_ingest": False,
        "has_failures": True,
        "unusable_source_ids": ["project2_project3.postgres.warehouse"],
    }
    assert len(payload["results"]) == 2


def test_build_default_probe_results_can_skip_ports(tmp_path: Path) -> None:
    module = load_probe_sources_module()
    create_minimal_repo_layout(tmp_path)

    results = module.build_default_probe_results(
        repo_root=tmp_path,
        include_ports=False,
    )

    assert len(results) == 5
    assert {result.status for result in results} == {ProbeStatus.AVAILABLE}


def test_main_writes_json_report_without_ports(tmp_path: Path) -> None:
    module = load_probe_sources_module()
    create_minimal_repo_layout(tmp_path)

    output_path = tmp_path / "probe-report.json"
    exit_code = module.main(
        [
            "--repo-root",
            str(tmp_path),
            "--skip-ports",
            "--output",
            str(output_path),
            "--pretty",
        ]
    )

    payload = json.loads(output_path.read_text(encoding="utf-8"))

    assert exit_code == 0
    assert payload["summary"]["total_count"] == 5
    assert payload["summary"]["available_count"] == 5
    assert payload["summary"]["can_ingest"] is True
    assert len(payload["results"]) == 5


def test_default_tcp_sources_probe_only_host_reachable_project4_api_port() -> None:
    module = load_probe_sources_module()

    ports = {port for _source_id, _host, port in module.DEFAULT_TCP_SOURCES}
    hosts = {host for _source_id, host, _port in module.DEFAULT_TCP_SOURCES}

    assert 8004 not in ports
    assert ("project4.api.compose", "127.0.0.1", 8014) in module.DEFAULT_TCP_SOURCES
    assert hosts == {"127.0.0.1"}

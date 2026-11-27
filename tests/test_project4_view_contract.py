"""Tests that the ML-Pipeline-Anomaly-Detection view contract matches what was verified live.

The expected signatures below were read from the live ML-Pipeline-Anomaly-Detection database as the
read-only reader role. The tests recompute each signature from the committed
column lists, in the YAML contract and in the code, so a changed, added,
removed, or reordered column fails here.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from project5_ai.sources.project4_views import (
    PROJECT4_INTEGRATION_SCHEMA,
    PROJECT4_SCHEMA_VERSION,
    PROJECT4_SOURCE_SYSTEM,
    PROJECT4_VIEWS,
    Project4ViewColumn,
    Project4ViewSpec,
    compute_view_signature,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PROJECT4_CONTRACT_PATH = REPO_ROOT / "contracts" / "project4_sources.yaml"

LIVE_VIEW_FACTS = {
    "model_metadata": (26, "6ac0c9195b96abda9db79a6822b10dbd", "ml_model_registry"),
    "prediction_outputs": (23, "36f6f02f015e3c84cdfbbc68bfc67364", "anomaly_predictions"),
    "drift_validation_rollback": (22, "093e2da8861ba8a59567bcf5d0692daa", "ml_observability"),
}
LINEAGE_COLUMNS = (
    ("source_project", "text"),
    ("source_system", "text"),
    ("source_entity", "text"),
    ("source_record_id", "text"),
    ("event_timestamp", "timestamp with time zone"),
    ("schema_version", "text"),
    ("domain_tag", "text"),
    ("recorded_at", "timestamp with time zone"),
)
VERIFIED_ON = "2026-11-27"
WRITE_ENDPOINTS = ("/predict", "/predict/batch", "/admin/rollback")


def load_contract() -> dict[str, Any]:
    return yaml.safe_load(PROJECT4_CONTRACT_PATH.read_text(encoding="utf-8"))


def contract_source(source_id: str) -> dict[str, Any]:
    matches = [item for item in load_contract()["sources"] if item["source_id"] == source_id]
    assert len(matches) == 1
    return matches[0]


def contract_columns(source: dict[str, Any]) -> tuple[Project4ViewColumn, ...]:
    return tuple(Project4ViewColumn(item["name"], item["type"]) for item in source["columns"])


def test_code_lists_exactly_the_three_integration_views() -> None:
    assert tuple(view.view_name for view in PROJECT4_VIEWS) == tuple(LIVE_VIEW_FACTS)
    assert len({view.source_id for view in PROJECT4_VIEWS}) == 3
    assert len({view.domain_tag for view in PROJECT4_VIEWS}) == 3


@pytest.mark.parametrize("view", PROJECT4_VIEWS, ids=lambda view: view.view_name)
def test_code_view_columns_reproduce_the_live_signature(view: Project4ViewSpec) -> None:
    column_count, signature, domain_tag = LIVE_VIEW_FACTS[view.view_name]

    assert view.column_count == column_count
    assert len(set(view.column_names)) == column_count
    assert compute_view_signature(view.columns) == signature
    assert view.signature == signature
    assert view.domain_tag == domain_tag
    assert view.schema == PROJECT4_INTEGRATION_SCHEMA == "integration"
    assert view.schema_version == PROJECT4_SCHEMA_VERSION == "project4.integration.v1"
    assert view.qualified_name == f"integration.{view.view_name}"
    assert view.source_id == f"project4.postgres.{view.view_name}"


@pytest.mark.parametrize("view", PROJECT4_VIEWS, ids=lambda view: view.view_name)
def test_yaml_view_columns_reproduce_the_live_signature(view: Project4ViewSpec) -> None:
    column_count, signature, _domain_tag = LIVE_VIEW_FACTS[view.view_name]
    source = contract_source(view.source_id)

    assert source["column_count"] == column_count
    assert len(source["columns"]) == column_count
    assert compute_view_signature(contract_columns(source)) == signature
    assert source["column_signature_md5"] == signature


@pytest.mark.parametrize("view", PROJECT4_VIEWS, ids=lambda view: view.view_name)
def test_yaml_and_code_agree_on_every_view(view: Project4ViewSpec) -> None:
    source = contract_source(view.source_id)

    assert contract_columns(source) == view.columns
    assert source["column_signature_md5"] == view.signature
    assert source["source_type"] == "view"
    assert source["expected_schema"] == view.schema
    assert source["expected_view"] == view.view_name
    assert source["source_entity"] == view.view_name
    assert source["schema_version"] == view.schema_version
    assert source["domain_tag"] == view.domain_tag
    assert source["source_system"] == PROJECT4_SOURCE_SYSTEM == "postgresql"
    assert source["expected_host"] == "127.0.0.1"
    assert source["expected_port"] == 5435
    assert source["expected_database"] == "project4_ml"


@pytest.mark.parametrize("view", PROJECT4_VIEWS, ids=lambda view: view.view_name)
def test_every_view_starts_with_the_shared_lineage_columns(view: Project4ViewSpec) -> None:
    opening = tuple((column.name, column.data_type) for column in view.columns[:8])

    assert opening == LINEAGE_COLUMNS


def test_view_signature_changes_when_columns_change() -> None:
    columns = PROJECT4_VIEWS[0].columns
    retyped = (Project4ViewColumn(columns[0].name, "integer"), *columns[1:])

    assert compute_view_signature(columns[::-1]) != compute_view_signature(columns)
    assert compute_view_signature(columns[:-1]) != compute_view_signature(columns)
    assert compute_view_signature(retyped) != compute_view_signature(columns)


def test_contract_lists_no_postgres_source_outside_the_three_views() -> None:
    postgres_ids = [
        item["source_id"]
        for item in load_contract()["sources"]
        if item["source_system"] == "postgresql"
    ]

    assert postgres_ids == [view.source_id for view in PROJECT4_VIEWS]
    assert "table_or_view" not in PROJECT4_CONTRACT_PATH.read_text(encoding="utf-8")


def test_only_the_three_views_are_marked_verified() -> None:
    contract = load_contract()
    view_ids = {view.source_id for view in PROJECT4_VIEWS}
    views = [item for item in contract["sources"] if item["source_id"] in view_ids]
    others = [item for item in contract["sources"] if item["source_id"] not in view_ids]

    assert contract["contract_status"] == "views_verified"
    assert contract["runtime_availability"] == "unverified"
    assert len(views) == 3
    assert [item["source_id"] for item in others] == [
        "project4.api.inference_service",
        "project4.api.metrics",
        "project4.files.docs_reports",
    ]
    for item in views:
        assert item["availability"] == "verified"
        assert item["verified_on"] == VERIFIED_ON
        assert item["ingestion_mode"] == "snapshot_on_request"
    for item in others:
        assert item["availability"] == "unverified"
        assert "verified_on" not in item
        assert item["ingestion_mode"].startswith("planned_")


def test_verification_records_its_date_identity_target_and_evidence() -> None:
    verification = load_contract()["verification"]
    evidence = " ".join(verification["what_was_verified"])

    assert verification["verified_on"] == VERIFIED_ON
    assert verification["verified_as"] == "project5_reader"
    assert verification["verified_against"] == "127.0.0.1:5435/project4_ml"
    assert "three views of schema integration" in verification["scope"]
    assert "No other source in this file." in verification["scope"]
    assert "column_signature_md5" in evidence
    assert "denied the ml schema" in evidence
    assert "with ML-Pipeline-Anomaly-Detection at commit c8957d7" in evidence
    assert "2,269 records" in evidence
    assert "7 from model_metadata" in evidence
    assert "2,000 from prediction_outputs" in evidence
    assert "a truncated slice of the 59,255 anomalies" in evidence
    assert "batch run 0cbe4b79-5fd9-4628-bb01-b7eeaf918cf7, the latest" in evidence
    assert "out of 2,388,413 rows in the view" in evidence
    assert "262 from drift_validation_rollback (all of its rows)" in evidence
    assert "A repeat run upserted 0 and skipped 2,269." in evidence
    assert "built in a new, empty directory" in evidence
    assert 7 + 2000 + 262 == 2269


def test_verification_says_what_it_does_not_assert() -> None:
    verification = load_contract()["verification"]
    not_asserted = " ".join(verification["not_asserted"])
    asserted = " ".join([verification["scope"], *verification["what_was_verified"]])

    assert "Not the rows." in verification["what_a_signature_covers"]
    assert "running or reachable now" in not_asserted
    assert "correct or complete" in not_asserted
    assert "API, metrics or file sources of ML-Pipeline-Anomaly-Detection" in not_asserted
    assert (
        "Real-time-personalization-pipeline or Batch-Lakehouse-Marketing-Analytics (with its "
        "warehouse layer)"
    ) in not_asserted
    for other in (
        "Project 1",
        "Project 2",
        "Project 3",
        "project1",
        "project2",
        "project3",
        "Real-time-personalization-pipeline",
        "Batch-Lakehouse-Marketing-Analytics",
    ):
        assert other not in asserted
    for claim in ("correct", "complete", "running", "available"):
        assert claim not in asserted


def test_write_endpoints_are_not_listed_as_readable_sources() -> None:
    api_source = contract_source("project4.api.inference_service")

    assert api_source["expected_endpoints"] == ["/health", "/model/active", "/metrics"]
    assert tuple(api_source["write_endpoints_never_called"]) == WRITE_ENDPOINTS
    for endpoint in WRITE_ENDPOINTS:
        assert endpoint not in api_source["expected_endpoints"]
    for item in load_contract()["sources"]:
        for key in ("expected_endpoints", "expected_endpoint_hint", "expected_url_hints"):
            listed = str(item.get(key, ""))
            assert "rollback" not in listed
            assert "predict" not in listed

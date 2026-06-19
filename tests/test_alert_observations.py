"""Tests for validated local alert observation snapshots."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from project5_ai.alerts import (
    DEFAULT_ALERT_OBSERVATION_NAMES,
    PROJECT5_EMPTY_RETRIEVAL_TOTAL_INCREASE_5M,
    PROJECT5_INDEX_AGE_SECONDS,
    AlertObservationSnapshot,
    build_alert_observation_snapshot,
    build_index_age_observation_snapshot,
)


def fixed_now() -> datetime:
    return datetime(2026, 6, 19, 14, 0, tzinfo=UTC)


def test_build_alert_observation_snapshot_normalizes_values() -> None:
    snapshot = build_alert_observation_snapshot(
        {
            " project5_empty_retrieval_total_increase_5m ": 7,
            PROJECT5_INDEX_AGE_SECONDS: 3600.5,
        },
        observed_at=fixed_now(),
        source=" local_test ",
        details={"window": "5m"},
    )

    assert snapshot.source == "local_test"
    assert snapshot.observation_count == 2
    assert snapshot.observations[PROJECT5_EMPTY_RETRIEVAL_TOTAL_INCREASE_5M] == 7.0
    assert snapshot.observations[PROJECT5_INDEX_AGE_SECONDS] == 3600.5
    assert snapshot.details == {"window": "5m"}


def test_observation_snapshot_returns_mapping_for_rules() -> None:
    snapshot = AlertObservationSnapshot(
        observations={PROJECT5_EMPTY_RETRIEVAL_TOTAL_INCREASE_5M: 5},
        observed_at=fixed_now(),
    )

    assert snapshot.for_rules() == {
        PROJECT5_EMPTY_RETRIEVAL_TOTAL_INCREASE_5M: 5.0
    }


def test_observation_snapshot_serializes_to_dict() -> None:
    snapshot = AlertObservationSnapshot(
        observations={PROJECT5_INDEX_AGE_SECONDS: 10},
        observed_at=fixed_now(),
        source="unit_test",
    )

    payload = snapshot.to_dict()

    assert payload == {
        "observed_at": "2026-06-19T14:00:00+00:00",
        "source": "unit_test",
        "observations": {PROJECT5_INDEX_AGE_SECONDS: 10.0},
        "details": {},
    }


def test_observation_snapshot_rejects_blank_observation_name() -> None:
    with pytest.raises(ValueError, match="observation names"):
        AlertObservationSnapshot(observations={" ": 1}, observed_at=fixed_now())


def test_observation_snapshot_rejects_boolean_value() -> None:
    with pytest.raises(TypeError, match="not boolean"):
        AlertObservationSnapshot(observations={PROJECT5_INDEX_AGE_SECONDS: True})


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")])
def test_observation_snapshot_rejects_non_finite_values(bad_value: float) -> None:
    with pytest.raises(ValueError, match="finite"):
        AlertObservationSnapshot(observations={PROJECT5_INDEX_AGE_SECONDS: bad_value})


def test_observation_snapshot_rejects_naive_observed_at() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        AlertObservationSnapshot(
            observations={PROJECT5_INDEX_AGE_SECONDS: 1},
            observed_at=datetime(2026, 6, 19, 14, 0),
        )


def test_observation_snapshot_rejects_blank_source() -> None:
    with pytest.raises(ValueError, match="source"):
        AlertObservationSnapshot(
            observations={PROJECT5_INDEX_AGE_SECONDS: 1},
            observed_at=fixed_now(),
            source=" ",
        )


def test_default_observation_names_cover_alert_rule_inputs() -> None:
    assert DEFAULT_ALERT_OBSERVATION_NAMES == {
        "project5_index_age_seconds",
        "project5_empty_retrieval_total_increase_5m",
        "project5_low_score_retrieval_total_increase_5m",
        "project5_llm_provider_failure_total_increase_5m",
        "project5_embedding_failure_total_increase_5m",
        "project5_chunk_validation_failure_total_increase_5m",
        "project5_rag_eval_regression_total_increase_1h",
    }


def test_build_index_age_observation_snapshot_from_manifest(tmp_path: Path) -> None:
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "backend_name": "local_numpy",
                "collection_name": "project5_local",
                "index_version": "local-index-v001",
                "updated_at": "2026-06-19T13:00:00+00:00",
                "vector_count": 2,
            }
        ),
        encoding="utf-8",
    )

    snapshot = build_index_age_observation_snapshot(
        manifest_path,
        observed_at=fixed_now(),
    )

    assert snapshot.observations == {PROJECT5_INDEX_AGE_SECONDS: 3600.0}
    assert snapshot.details["manifest_found"] is True
    assert snapshot.details["manifest_updated_at"] == "2026-06-19T13:00:00+00:00"
    assert snapshot.details["backend_name"] == "local_numpy"
    assert snapshot.details["vector_count"] == 2


def test_build_index_age_observation_snapshot_returns_empty_when_manifest_missing(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "missing-manifest.json"

    snapshot = build_index_age_observation_snapshot(
        manifest_path,
        observed_at=fixed_now(),
    )

    assert snapshot.observations == {}
    assert snapshot.details == {
        "manifest_path": str(manifest_path),
        "manifest_found": False,
    }


def test_build_index_age_observation_snapshot_rejects_missing_updated_at(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps({"vector_count": 2}), encoding="utf-8")

    with pytest.raises(ValueError, match="updated_at"):
        build_index_age_observation_snapshot(manifest_path, observed_at=fixed_now())


def test_build_index_age_observation_snapshot_rejects_naive_updated_at(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps({"updated_at": "2026-06-19T13:00:00"}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="timezone-aware"):
        build_index_age_observation_snapshot(manifest_path, observed_at=fixed_now())


def test_alert_observation_exports_are_available() -> None:
    import project5_ai.alerts as alerts

    assert alerts.AlertObservationSnapshot is AlertObservationSnapshot
    assert alerts.PROJECT5_INDEX_AGE_SECONDS == PROJECT5_INDEX_AGE_SECONDS
    assert alerts.build_alert_observation_snapshot is build_alert_observation_snapshot
    assert alerts.build_index_age_observation_snapshot is (
        build_index_age_observation_snapshot
    )

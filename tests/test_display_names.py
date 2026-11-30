"""Tests for the repository names shown for stored source values."""

from __future__ import annotations

import pytest

from project5_ai.display_names import (
    IDENTIFIER_SEPARATORS,
    REPOSITORY_NAMES,
    display_identifier,
    repository_name,
)

ANOMALY = "ML-Pipeline-Anomaly-Detection"
PERSONALIZATION = "Real-time-personalization-pipeline"
LAKEHOUSE = "Batch-Lakehouse-Marketing-Analytics"


def test_the_table_holds_exactly_the_four_stored_values() -> None:
    assert dict(REPOSITORY_NAMES) == {
        "project1": PERSONALIZATION,
        "project2": LAKEHOUSE,
        "project3": LAKEHOUSE,
        "project4": ANOMALY,
    }
    assert IDENTIFIER_SEPARATORS == "_.:-/"


def test_the_table_cannot_be_changed() -> None:
    with pytest.raises(TypeError):
        REPOSITORY_NAMES["project9"] = "Other"  # type: ignore[index]


@pytest.mark.parametrize(("stored", "name"), sorted(REPOSITORY_NAMES.items()))
def test_each_stored_value_has_its_repository_name(stored: str, name: str) -> None:
    assert repository_name(stored) == name
    assert display_identifier(stored) == name


@pytest.mark.parametrize(
    "value",
    ["project5", "project40", "Project4", "PROJECT4", "project", "", "—", "project4 "],
)
def test_any_other_source_project_is_shown_unchanged(value: str) -> None:
    assert repository_name(value) == value


@pytest.mark.parametrize(
    ("identifier", "shown"),
    [
        ("project4.postgres.model_metadata", f"{ANOMALY}.postgres.model_metadata"),
        ("project4.integration.v1", f"{ANOMALY}.integration.v1"),
        (
            "chunk_ragdoc_project4_model_metadata_isolation_forest_v004_0000",
            f"chunk_ragdoc_{ANOMALY}_model_metadata_isolation_forest_v004_0000",
        ),
        ("project1.api.features", f"{PERSONALIZATION}.api.features"),
        ("project2_project3_sources", f"{LAKEHOUSE}_{LAKEHOUSE}_sources"),
        ("a_project4", f"a_{ANOMALY}"),
        ("a.project4", f"a.{ANOMALY}"),
        ("a:project4", f"a:{ANOMALY}"),
        ("a-project4", f"a-{ANOMALY}"),
        ("a/project4", f"a/{ANOMALY}"),
        ("project4_a", f"{ANOMALY}_a"),
        ("project4.a", f"{ANOMALY}.a"),
        ("project4:a", f"{ANOMALY}:a"),
        ("project4-a", f"{ANOMALY}-a"),
        ("project4/a", f"{ANOMALY}/a"),
        ("project4_project4", f"{ANOMALY}_{ANOMALY}"),
    ],
)
def test_a_stored_value_that_is_a_whole_part_is_shown_by_name(identifier: str, shown: str) -> None:
    assert display_identifier(identifier) == shown


@pytest.mark.parametrize(
    "identifier",
    [
        "project40",
        "project40.postgres.model_metadata",
        "xproject4",
        "xproject4.postgres",
        "project4x",
        "Project4.postgres.model_metadata",
        "project5_ai",
        "isolation_forest:v004",
        "evt_sample_001",
        "",
    ],
)
def test_a_stored_value_inside_a_longer_part_is_unchanged(identifier: str) -> None:
    assert display_identifier(identifier) == identifier

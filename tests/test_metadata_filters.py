"""Tests for typed retrieval metadata filters."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from datetime import UTC, datetime

import pytest

from project5_ai.retrieval.filters import (
    MetadataFilterValidationError,
    RetrievalMetadataFilters,
    SecurityClassification,
)
from project5_ai.vector_store.models import VectorFilterOperator


def condition_tuples(filters: RetrievalMetadataFilters) -> list[tuple[str, str, object]]:
    return [
        (condition.field_name, condition.operator.value, condition.value)
        for condition in filters.to_vector_store_filter().conditions
    ]


def test_empty_metadata_filters_create_empty_vector_filter() -> None:
    filters = RetrievalMetadataFilters()

    assert filters.is_empty is True
    assert filters.to_vector_store_filter().conditions == ()
    assert filters.to_trace_mapping() == {}


def test_metadata_filters_build_project4_anomaly_filter_conditions() -> None:
    filters = RetrievalMetadataFilters(
        source_project="project4",
        source_system="project4_ml",
        source_entity="anomaly_predictions",
        domain_tags=("ml_anomalies", "model_drift"),
        event_timestamp_start=datetime(2026, 6, 1, tzinfo=UTC),
        event_timestamp_end=datetime(2026, 6, 18, 23, 59, tzinfo=UTC),
        schema_version="feature_schema_v001",
        security_classification=SecurityClassification.INTERNAL,
    )

    assert filters.is_empty is False
    assert condition_tuples(filters) == [
        ("source_project", "eq", "project4"),
        ("source_system", "eq", "project4_ml"),
        ("source_entity", "eq", "anomaly_predictions"),
        ("domain_tag", "in", ("ml_anomalies", "model_drift")),
        ("event_timestamp", "gte", "2026-06-01T00:00:00+00:00"),
        ("event_timestamp", "lte", "2026-06-18T23:59:00+00:00"),
        ("schema_version", "eq", "feature_schema_v001"),
        ("security_classification", "eq", "internal"),
    ]

    assert filters.to_trace_mapping() == {
        "source_project": "project4",
        "source_system": "project4_ml",
        "source_entity": "anomaly_predictions",
        "domain_tags": ["ml_anomalies", "model_drift"],
        "event_timestamp_start": "2026-06-01T00:00:00+00:00",
        "event_timestamp_end": "2026-06-18T23:59:00+00:00",
        "schema_version": "feature_schema_v001",
        "security_classification": "internal",
    }


def test_source_table_alias_maps_to_source_entity() -> None:
    filters = RetrievalMetadataFilters.for_source_table(
        source_project="project2",
        source_system="postgres",
        source_table="marts_customer_campaign_performance",
    )

    assert filters.source_entity == "marts_customer_campaign_performance"
    assert condition_tuples(filters) == [
        ("source_project", "eq", "project2"),
        ("source_system", "eq", "postgres"),
        ("source_entity", "eq", "marts_customer_campaign_performance"),
    ]


def test_security_classification_string_is_normalized() -> None:
    filters = RetrievalMetadataFilters(security_classification=" INTERNAL ")

    assert filters.security_classification == "internal"
    assert condition_tuples(filters) == [
        ("security_classification", "eq", "internal"),
    ]


@pytest.mark.parametrize(
    "field_name",
    (
        "source_project",
        "source_system",
        "source_entity",
        "schema_version",
    ),
)
def test_metadata_filters_reject_empty_text_fields(field_name: str) -> None:
    with pytest.raises(
        MetadataFilterValidationError,
        match=f"{field_name} must not be empty",
    ):
        RetrievalMetadataFilters(**{field_name: "   "})


def test_metadata_filters_reject_string_domain_tags() -> None:
    with pytest.raises(
        MetadataFilterValidationError,
        match="domain_tags must be a sequence of strings",
    ):
        RetrievalMetadataFilters(domain_tags="ml_anomalies")  # type: ignore[arg-type]


def test_metadata_filters_reject_empty_domain_tag_value() -> None:
    with pytest.raises(
        MetadataFilterValidationError,
        match=r"domain_tags\[1\] must not be empty",
    ):
        RetrievalMetadataFilters(domain_tags=("ml_anomalies", "   "))


def test_metadata_filters_reject_naive_timestamp_range_values() -> None:
    with pytest.raises(
        MetadataFilterValidationError,
        match="event_timestamp_start must be timezone-aware",
    ):
        RetrievalMetadataFilters(
            event_timestamp_start=datetime(2026, 6, 1),
        )

    with pytest.raises(
        MetadataFilterValidationError,
        match="event_timestamp_end must be timezone-aware",
    ):
        RetrievalMetadataFilters(
            event_timestamp_end=datetime(2026, 6, 18),
        )


def test_metadata_filters_reject_invalid_timestamp_range() -> None:
    with pytest.raises(
        MetadataFilterValidationError,
        match="event_timestamp_start must be before or equal to event_timestamp_end",
    ):
        RetrievalMetadataFilters(
            event_timestamp_start=datetime(2026, 6, 19, tzinfo=UTC),
            event_timestamp_end=datetime(2026, 6, 18, tzinfo=UTC),
        )


def test_metadata_filters_reject_unknown_security_classification() -> None:
    with pytest.raises(
        MetadataFilterValidationError,
        match="security_classification must be one of",
    ):
        RetrievalMetadataFilters(security_classification="top_secret")


def test_metadata_filters_are_immutable() -> None:
    filters = RetrievalMetadataFilters(source_project="project1")

    with pytest.raises(FrozenInstanceError):
        filters.source_project = "project4"  # type: ignore[misc]


def test_vector_filter_uses_expected_range_and_in_operators() -> None:
    filters = RetrievalMetadataFilters(
        domain_tags=("streaming_events",),
        event_timestamp_start=datetime(2026, 6, 17, 8, 30, tzinfo=UTC),
        event_timestamp_end=datetime(2026, 6, 17, 8, 31, tzinfo=UTC),
    )

    conditions = filters.to_vector_store_filter().conditions

    assert conditions[0].operator is VectorFilterOperator.IN
    assert conditions[1].operator is VectorFilterOperator.GTE
    assert conditions[2].operator is VectorFilterOperator.LTE

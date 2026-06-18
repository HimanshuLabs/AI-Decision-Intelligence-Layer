"""Typed retrieval metadata filters.

This module converts user-facing retrieval filter criteria into vector-store
metadata filter conditions. It keeps filtering explicit, validated, and
lineage-aware before any answer generation or LLM integration.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Any

from project5_ai.vector_store.models import (
    MetadataFilter,
    VectorFilterOperator,
    VectorStoreFilter,
)


class MetadataFilterValidationError(ValueError):
    """Raised when retrieval metadata filter criteria are invalid."""


class SecurityClassification(StrEnum):
    """Supported security classification placeholders for retrieval filtering."""

    PUBLIC = "public"
    INTERNAL = "internal"
    CONFIDENTIAL = "confidential"
    RESTRICTED = "restricted"


def _normalize_optional_text(value: str | None, field_name: str) -> str | None:
    if value is None:
        return None

    normalized = value.strip()
    if not normalized:
        raise MetadataFilterValidationError(f"{field_name} must not be empty.")

    return normalized


def _normalize_domain_tags(domain_tags: Sequence[str] | None) -> tuple[str, ...]:
    if domain_tags is None:
        return ()

    if isinstance(domain_tags, str):
        raise MetadataFilterValidationError("domain_tags must be a sequence of strings.")

    normalized: list[str] = []
    for index, tag in enumerate(domain_tags):
        if not isinstance(tag, str):
            raise MetadataFilterValidationError(
                f"domain_tags[{index}] must be a string."
            )

        stripped = tag.strip()
        if not stripped:
            raise MetadataFilterValidationError(
                f"domain_tags[{index}] must not be empty."
            )

        normalized.append(stripped)

    return tuple(normalized)


def _require_timezone_aware(value: datetime | None, field_name: str) -> datetime | None:
    if value is None:
        return None

    if value.tzinfo is None or value.utcoffset() is None:
        raise MetadataFilterValidationError(f"{field_name} must be timezone-aware.")

    return value


def _normalize_security_classification(
    value: SecurityClassification | str | None,
) -> str | None:
    if value is None:
        return None

    if isinstance(value, SecurityClassification):
        return value.value

    normalized = value.strip().lower()
    if not normalized:
        raise MetadataFilterValidationError(
            "security_classification must not be empty."
        )

    try:
        return SecurityClassification(normalized).value
    except ValueError as exc:
        allowed = ", ".join(item.value for item in SecurityClassification)
        raise MetadataFilterValidationError(
            f"security_classification must be one of: {allowed}."
        ) from exc


@dataclass(frozen=True, slots=True)
class RetrievalMetadataFilters:
    """Typed metadata criteria for retrieval-time filtering."""

    source_project: str | None = None
    source_system: str | None = None
    source_entity: str | None = None
    domain_tags: Sequence[str] | None = field(default_factory=tuple)
    event_timestamp_start: datetime | None = None
    event_timestamp_end: datetime | None = None
    schema_version: str | None = None
    security_classification: SecurityClassification | str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "source_project",
            _normalize_optional_text(self.source_project, "source_project"),
        )
        object.__setattr__(
            self,
            "source_system",
            _normalize_optional_text(self.source_system, "source_system"),
        )
        object.__setattr__(
            self,
            "source_entity",
            _normalize_optional_text(self.source_entity, "source_entity"),
        )
        object.__setattr__(
            self,
            "domain_tags",
            _normalize_domain_tags(self.domain_tags),
        )
        object.__setattr__(
            self,
            "event_timestamp_start",
            _require_timezone_aware(
                self.event_timestamp_start,
                "event_timestamp_start",
            ),
        )
        object.__setattr__(
            self,
            "event_timestamp_end",
            _require_timezone_aware(
                self.event_timestamp_end,
                "event_timestamp_end",
            ),
        )
        object.__setattr__(
            self,
            "schema_version",
            _normalize_optional_text(self.schema_version, "schema_version"),
        )
        object.__setattr__(
            self,
            "security_classification",
            _normalize_security_classification(self.security_classification),
        )

        if (
            self.event_timestamp_start is not None
            and self.event_timestamp_end is not None
            and self.event_timestamp_start > self.event_timestamp_end
        ):
            raise MetadataFilterValidationError(
                "event_timestamp_start must be before or equal to event_timestamp_end."
            )

    @classmethod
    def for_source_table(
        cls,
        *,
        source_table: str,
        source_project: str | None = None,
        source_system: str | None = None,
        domain_tags: Sequence[str] | None = None,
        event_timestamp_start: datetime | None = None,
        event_timestamp_end: datetime | None = None,
        schema_version: str | None = None,
        security_classification: SecurityClassification | str | None = None,
    ) -> RetrievalMetadataFilters:
        """Build filters using source_table as an alias for source_entity."""
        return cls(
            source_project=source_project,
            source_system=source_system,
            source_entity=source_table,
            domain_tags=domain_tags,
            event_timestamp_start=event_timestamp_start,
            event_timestamp_end=event_timestamp_end,
            schema_version=schema_version,
            security_classification=security_classification,
        )

    @property
    def is_empty(self) -> bool:
        """Return whether no metadata criteria were provided."""
        return not self.to_vector_store_filter().conditions

    def to_vector_store_filter(self) -> VectorStoreFilter:
        """Convert typed metadata criteria to vector-store filter conditions."""
        conditions: list[MetadataFilter] = []

        if self.source_project is not None:
            conditions.append(
                MetadataFilter(
                    field_name="source_project",
                    operator=VectorFilterOperator.EQ,
                    value=self.source_project,
                )
            )

        if self.source_system is not None:
            conditions.append(
                MetadataFilter(
                    field_name="source_system",
                    operator=VectorFilterOperator.EQ,
                    value=self.source_system,
                )
            )

        if self.source_entity is not None:
            conditions.append(
                MetadataFilter(
                    field_name="source_entity",
                    operator=VectorFilterOperator.EQ,
                    value=self.source_entity,
                )
            )

        if self.domain_tags:
            conditions.append(
                MetadataFilter(
                    field_name="domain_tag",
                    operator=VectorFilterOperator.IN,
                    value=tuple(self.domain_tags),
                )
            )

        if self.event_timestamp_start is not None:
            conditions.append(
                MetadataFilter(
                    field_name="event_timestamp",
                    operator=VectorFilterOperator.GTE,
                    value=self.event_timestamp_start.isoformat(),
                )
            )

        if self.event_timestamp_end is not None:
            conditions.append(
                MetadataFilter(
                    field_name="event_timestamp",
                    operator=VectorFilterOperator.LTE,
                    value=self.event_timestamp_end.isoformat(),
                )
            )

        if self.schema_version is not None:
            conditions.append(
                MetadataFilter(
                    field_name="schema_version",
                    operator=VectorFilterOperator.EQ,
                    value=self.schema_version,
                )
            )

        if self.security_classification is not None:
            conditions.append(
                MetadataFilter(
                    field_name="security_classification",
                    operator=VectorFilterOperator.EQ,
                    value=self.security_classification,
                )
            )

        return VectorStoreFilter(conditions=tuple(conditions))

    def to_trace_mapping(self) -> dict[str, Any]:
        """Return a JSON-serializable filter summary for retrieval traces/logs."""
        payload: dict[str, Any] = {}

        if self.source_project is not None:
            payload["source_project"] = self.source_project

        if self.source_system is not None:
            payload["source_system"] = self.source_system

        if self.source_entity is not None:
            payload["source_entity"] = self.source_entity

        if self.domain_tags:
            payload["domain_tags"] = list(self.domain_tags)

        if self.event_timestamp_start is not None:
            payload["event_timestamp_start"] = self.event_timestamp_start.isoformat()

        if self.event_timestamp_end is not None:
            payload["event_timestamp_end"] = self.event_timestamp_end.isoformat()

        if self.schema_version is not None:
            payload["schema_version"] = self.schema_version

        if self.security_classification is not None:
            payload["security_classification"] = self.security_classification

        return payload

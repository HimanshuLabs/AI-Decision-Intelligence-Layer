"""Validated local observation snapshots for alert rule evaluation.

The alert runner evaluates rules against caller-provided metric observations.
This module provides a typed boundary for those observations without requiring
Prometheus, Alertmanager, PostgreSQL, or external notification services.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from math import isfinite
from pathlib import Path
from typing import Any

from project5_ai.alerts.models import current_utc_timestamp
from project5_ai.indexing.index_snapshot import (
    MANIFEST_FILENAME,
    check_term_statistics,
    resolve_index_snapshot,
    snapshot_requires_verification,
)

PROJECT5_INDEX_AGE_SECONDS = "project5_index_age_seconds"
PROJECT5_EMPTY_RETRIEVAL_TOTAL_INCREASE_5M = (
    "project5_empty_retrieval_total_increase_5m"
)
PROJECT5_LOW_SCORE_RETRIEVAL_TOTAL_INCREASE_5M = (
    "project5_low_score_retrieval_total_increase_5m"
)
PROJECT5_LLM_PROVIDER_FAILURE_TOTAL_INCREASE_5M = (
    "project5_llm_provider_failure_total_increase_5m"
)
PROJECT5_EMBEDDING_FAILURE_TOTAL_INCREASE_5M = (
    "project5_embedding_failure_total_increase_5m"
)
PROJECT5_CHUNK_VALIDATION_FAILURE_TOTAL_INCREASE_5M = (
    "project5_chunk_validation_failure_total_increase_5m"
)
PROJECT5_RAG_EVAL_REGRESSION_TOTAL_INCREASE_1H = (
    "project5_rag_eval_regression_total_increase_1h"
)

DEFAULT_ALERT_OBSERVATION_NAMES = frozenset(
    {
        PROJECT5_INDEX_AGE_SECONDS,
        PROJECT5_EMPTY_RETRIEVAL_TOTAL_INCREASE_5M,
        PROJECT5_LOW_SCORE_RETRIEVAL_TOTAL_INCREASE_5M,
        PROJECT5_LLM_PROVIDER_FAILURE_TOTAL_INCREASE_5M,
        PROJECT5_EMBEDDING_FAILURE_TOTAL_INCREASE_5M,
        PROJECT5_CHUNK_VALIDATION_FAILURE_TOTAL_INCREASE_5M,
        PROJECT5_RAG_EVAL_REGRESSION_TOTAL_INCREASE_1H,
    }
)


def _require_timezone_aware(value: datetime, field_name: str) -> None:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field_name} must be timezone-aware.")


def _validate_observation_name(name: str) -> str:
    normalized = name.strip()
    if not normalized:
        raise ValueError("observation names must be non-empty strings.")
    return normalized


def _validate_observation_value(value: float | int) -> float:
    if isinstance(value, bool):
        raise TypeError("observation values must be numeric and not boolean.")

    numeric_value = float(value)
    if not isfinite(numeric_value):
        raise ValueError("observation values must be finite numbers.")

    return numeric_value


@dataclass(frozen=True, slots=True)
class AlertObservationSnapshot:
    """Validated metric observations for one local alert evaluation run."""

    observations: Mapping[str, float | int]
    observed_at: datetime = field(default_factory=current_utc_timestamp)
    source: str = "local_manual"
    details: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_timezone_aware(self.observed_at, "observed_at")

        source = self.source.strip()
        if not source:
            raise ValueError("source must be a non-empty string.")

        normalized_observations = {
            _validate_observation_name(name): _validate_observation_value(value)
            for name, value in self.observations.items()
        }

        object.__setattr__(self, "source", source)
        object.__setattr__(self, "observations", normalized_observations)
        object.__setattr__(self, "details", dict(self.details))

    @property
    def observation_count(self) -> int:
        """Return the number of observations in the snapshot."""

        return len(self.observations)

    def for_rules(self) -> dict[str, float]:
        """Return observations in the mapping shape expected by alert rules."""

        return dict(self.observations)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the observation snapshot for logs, JSONL, or audit output."""

        return {
            "observed_at": self.observed_at.isoformat(),
            "source": self.source,
            "observations": dict(self.observations),
            "details": dict(self.details),
        }


def build_alert_observation_snapshot(
    observations: Mapping[str, float | int],
    *,
    observed_at: datetime | None = None,
    source: str = "local_manual",
    details: Mapping[str, Any] | None = None,
) -> AlertObservationSnapshot:
    """Build a validated observation snapshot from caller-provided metrics."""

    return AlertObservationSnapshot(
        observations=observations,
        observed_at=observed_at or current_utc_timestamp(),
        source=source,
        details=details or {},
    )


def build_index_age_observation_snapshot(
    manifest_path: Path,
    *,
    observed_at: datetime | None = None,
    source: str = "local_vector_index_manifest",
) -> AlertObservationSnapshot:
    """Build an index-age observation from a local vector index manifest."""

    snapshot_time = observed_at or current_utc_timestamp()

    if not manifest_path.exists():
        return AlertObservationSnapshot(
            observations={},
            observed_at=snapshot_time,
            source=source,
            details={
                "manifest_path": str(manifest_path),
                "manifest_found": False,
            },
        )

    payload = json.loads(manifest_path.read_text(encoding="utf-8"))

    if manifest_path.name == MANIFEST_FILENAME and snapshot_requires_verification(
        manifest_path.parent
    ):
        resolved = resolve_index_snapshot(manifest_path.parent)
        if resolved is not None:
            # The search refuses term statistics it cannot parse; so does this reader.
            check_term_statistics(manifest_path.parent, resolved)
            payload = resolved.manifest

    updated_at_raw = payload.get("updated_at")
    if not isinstance(updated_at_raw, str) or not updated_at_raw.strip():
        raise ValueError("vector index manifest must include a non-empty updated_at field.")

    updated_at = datetime.fromisoformat(updated_at_raw)
    _require_timezone_aware(updated_at, "updated_at")

    age_seconds = max((snapshot_time - updated_at).total_seconds(), 0.0)

    return AlertObservationSnapshot(
        observations={PROJECT5_INDEX_AGE_SECONDS: age_seconds},
        observed_at=snapshot_time,
        source=source,
        details={
            "manifest_path": str(manifest_path),
            "manifest_found": True,
            "manifest_updated_at": updated_at.isoformat(),
            "backend_name": payload.get("backend_name"),
            "collection_name": payload.get("collection_name"),
            "index_version": payload.get("index_version"),
            "vector_count": payload.get("vector_count"),
        },
    )

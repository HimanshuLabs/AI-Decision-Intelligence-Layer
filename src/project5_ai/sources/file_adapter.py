"""Local file source extraction adapters.

The JSONL adapter probes file availability before extraction and degrades
gracefully when the file is absent. Valid JSONL objects are converted into
ExtractedSourceRecord instances with lineage metadata for later RAG document
generation.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from project5_ai.sources.base import (
    ExtractedSourceRecord,
    ExtractionResult,
    failed_extraction,
    skipped_extraction,
    successful_extraction,
)
from project5_ai.sources.probes import ProbeResult, probe_local_path


def _parse_optional_datetime(value: Any, field_name: str) -> datetime | None:
    """Parse an optional ISO-8601 datetime value."""
    if value is None:
        return None

    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be an ISO-8601 string when provided.")

    normalized = value.strip()
    if not normalized:
        return None

    if normalized.endswith("Z"):
        normalized = f"{normalized[:-1]}+00:00"

    parsed = datetime.fromisoformat(normalized)
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{field_name} must be timezone-aware.")

    return parsed


@dataclass(frozen=True, slots=True)
class JsonlFileSourceAdapter:
    """Local JSONL source adapter with availability-first extraction."""

    source_id: str
    path: Path | str
    source_project: str
    source_system: str
    source_entity: str
    domain_tag: str
    schema_version: str
    record_id_field: str = "source_record_id"
    text_field: str = "text"
    event_timestamp_field: str | None = "event_timestamp"
    pipeline_run_id: str | None = None
    max_records: int | None = None

    def probe(self) -> ProbeResult:
        """Check whether the configured JSONL source file exists."""
        return probe_local_path(
            source_id=self.source_id,
            path=self.path,
            expect_file=True,
        )

    def extract(self) -> ExtractionResult:
        """Extract JSONL records or skip cleanly when the file is unavailable."""
        probe_result = self.probe()

        if not probe_result.is_usable_for_ingestion:
            return skipped_extraction(
                source_id=self.source_id,
                message=(
                    "JSONL source file is not available for extraction: "
                    f"{probe_result.message}"
                ),
            )

        try:
            records = self._read_records()
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            return failed_extraction(
                source_id=self.source_id,
                message="JSONL extraction failed.",
                error=exc,
            )

        return successful_extraction(
            source_id=self.source_id,
            records=records,
            message="JSONL extraction completed.",
        )

    def _read_records(self) -> tuple[ExtractedSourceRecord, ...]:
        """Read and parse JSONL records from the configured local file."""
        records: list[ExtractedSourceRecord] = []
        source_path = Path(self.path).expanduser()

        with source_path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if self.max_records is not None and len(records) >= self.max_records:
                    break

                stripped = line.strip()
                if not stripped:
                    continue

                payload = json.loads(stripped)

                if not isinstance(payload, dict):
                    raise ValueError(
                        f"Line {line_number} must contain a JSON object."
                    )

                records.append(
                    self._payload_to_record(
                        payload=payload,
                        line_number=line_number,
                    )
                )

        return tuple(records)

    def _payload_to_record(
        self,
        *,
        payload: dict[str, Any],
        line_number: int,
    ) -> ExtractedSourceRecord:
        """Convert one parsed JSON object into an extracted source record."""
        source_record_id = payload.get(self.record_id_field)
        text = payload.get(self.text_field)

        if not isinstance(source_record_id, str) or not source_record_id.strip():
            raise ValueError(
                f"Line {line_number} is missing required string field "
                f"{self.record_id_field!r}."
            )

        if not isinstance(text, str) or not text.strip():
            raise ValueError(
                f"Line {line_number} is missing required string field "
                f"{self.text_field!r}."
            )

        event_timestamp = None
        if self.event_timestamp_field is not None:
            event_timestamp = _parse_optional_datetime(
                payload.get(self.event_timestamp_field),
                self.event_timestamp_field,
            )

        return ExtractedSourceRecord(
            source_id=self.source_id,
            source_project=self.source_project,
            source_system=self.source_system,
            source_entity=self.source_entity,
            source_record_id=source_record_id,
            domain_tag=self.domain_tag,
            schema_version=self.schema_version,
            payload=payload,
            text=text,
            event_timestamp=event_timestamp,
            pipeline_run_id=self.pipeline_run_id,
            extraction_metadata={
                "adapter": "jsonl_file",
                "path": str(Path(self.path).expanduser()),
                "line_number": line_number,
                "record_id_field": self.record_id_field,
                "text_field": self.text_field,
            },
        )

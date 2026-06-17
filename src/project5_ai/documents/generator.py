"""RAG document generation from extracted source records."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from datetime import datetime
from typing import Any

from project5_ai.documents.models import RagDocument, RagDocumentMetadata
from project5_ai.documents.templates import render_source_record_text, stringify_value

SAFE_ID_PATTERN = re.compile(r"[^a-zA-Z0-9_]+")


def normalize_identifier_part(value: Any) -> str:
    """Normalize a value for deterministic document IDs."""
    normalized = stringify_value(value).lower()
    normalized = normalized.replace("-", "_").replace(".", "_").replace("/", "_")
    normalized = SAFE_ID_PATTERN.sub("_", normalized)
    normalized = normalized.strip("_")
    return normalized or "unknown"


def build_document_id(record: Mapping[str, Any]) -> str:
    """Build a stable RAG document ID from source lineage fields."""
    source_project = normalize_identifier_part(record.get("source_project"))
    source_entity = normalize_identifier_part(record.get("source_entity"))
    source_record_id = normalize_identifier_part(record.get("source_record_id"))

    return f"ragdoc_{source_project}_{source_entity}_{source_record_id}"


def parse_datetime_value(value: Any, field_name: str) -> datetime:
    """Parse a timezone-aware datetime from a source record field."""
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        normalized = value.strip()
        if not normalized:
            raise ValueError(f"{field_name} must not be empty.")
        parsed = datetime.fromisoformat(normalized.replace("Z", "+00:00"))
    else:
        raise ValueError(f"{field_name} must be a datetime or ISO-8601 string.")

    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{field_name} must be timezone-aware.")

    return parsed


def parse_optional_datetime_value(value: Any, field_name: str) -> datetime | None:
    """Parse an optional timezone-aware datetime from a source record field."""
    if value is None:
        return None

    if isinstance(value, str) and not value.strip():
        return None

    return parse_datetime_value(value, field_name)


def require_record_string(record: Mapping[str, Any], field_name: str) -> str:
    """Return a required non-empty string field from a source record."""
    value = stringify_value(record.get(field_name))
    if value == "unknown":
        raise ValueError(f"{field_name} must not be empty.")
    return value


def build_document_metadata(record: Mapping[str, Any]) -> RagDocumentMetadata:
    """Build RAG document metadata from extracted source record lineage."""
    source_document_hash = require_record_string(record, "document_hash")

    return RagDocumentMetadata(
        source_id=require_record_string(record, "source_id"),
        source_project=require_record_string(record, "source_project"),
        source_system=require_record_string(record, "source_system"),
        source_entity=require_record_string(record, "source_entity"),
        source_record_id=require_record_string(record, "source_record_id"),
        domain_tag=require_record_string(record, "domain_tag"),
        schema_version=require_record_string(record, "schema_version"),
        source_document_hash=source_document_hash,
        event_timestamp=parse_optional_datetime_value(
            record.get("event_timestamp"),
            "event_timestamp",
        ),
        ingestion_timestamp=parse_datetime_value(
            record.get("ingestion_timestamp"),
            "ingestion_timestamp",
        ),
        pipeline_run_id=record.get("pipeline_run_id"),
        extra={
            "source_text": stringify_value(record.get("text")),
        },
    )


def generate_rag_document(record: Mapping[str, Any]) -> RagDocument:
    """Generate one RAG document from one extracted source record."""
    return RagDocument(
        document_id=build_document_id(record),
        text=render_source_record_text(record),
        metadata=build_document_metadata(record),
    )


def generate_rag_documents(records: Iterable[Mapping[str, Any]]) -> list[RagDocument]:
    """Generate RAG documents from extracted source records."""
    return [generate_rag_document(record) for record in records]

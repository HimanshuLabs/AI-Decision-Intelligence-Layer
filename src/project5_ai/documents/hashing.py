"""Deterministic SHA-256 hashing utilities for RAG documents."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from datetime import date, datetime
from decimal import Decimal
from enum import Enum
from pathlib import Path
from typing import Any

SHA256_HEX_LENGTH = 64
SHA256_HEX_ALPHABET = frozenset("0123456789abcdef")

DOCUMENT_HASH_FIELDS = (
    "document_id",
    "text",
    "metadata",
    "status",
)
CHUNK_HASH_FIELDS = (
    "chunk_id",
    "text",
    "word_count",
    "metadata",
)

# Fields that record when, or by which run, a record was processed. They are
# stored as metadata but never hashed, so an unchanged source record gets the
# same document hash and the same chunk hashes on every run.
PER_RUN_METADATA_FIELDS = (
    "ingestion_timestamp",
    "pipeline_run_id",
)
PER_RUN_EXTRA_FIELDS = ("generated_at",)


def normalize_for_hash(value: Any) -> Any:
    """Return a JSON-compatible value suitable for deterministic hashing."""
    if isinstance(value, Mapping):
        return {
            str(key): normalize_for_hash(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }

    if isinstance(value, str | int | float | bool) or value is None:
        return value

    if isinstance(value, datetime | date):
        return value.isoformat()

    if isinstance(value, Decimal):
        return str(value)

    if isinstance(value, Enum):
        return value.value

    if isinstance(value, Path):
        return str(value)

    if isinstance(value, Sequence) and not isinstance(value, str | bytes | bytearray):
        return [normalize_for_hash(item) for item in value]

    return str(value)


def canonical_json(value: Any) -> str:
    """Serialize a value into stable, compact JSON for hashing."""
    return json.dumps(
        normalize_for_hash(value),
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def sha256_text(value: str) -> str:
    """Return the lowercase SHA-256 hex digest for UTF-8 text."""
    if not isinstance(value, str):
        raise TypeError("value must be a string.")

    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def sha256_payload(value: Any) -> str:
    """Return the SHA-256 digest for a canonical JSON payload."""
    return sha256_text(canonical_json(value))


def is_sha256_hex(value: object) -> bool:
    """Return True when value is a canonical lowercase SHA-256 hex digest."""
    if not isinstance(value, str):
        return False

    return (
        len(value) == SHA256_HEX_LENGTH
        and value == value.lower()
        and all(character in SHA256_HEX_ALPHABET for character in value)
    )


def stable_hash_metadata(metadata: Any) -> Any:
    """Return metadata without per-run fields. A non-mapping value is returned as is."""
    if not isinstance(metadata, Mapping):
        return metadata

    stable = {
        key: value for key, value in metadata.items() if key not in PER_RUN_METADATA_FIELDS
    }
    extra = stable.get("extra")
    if isinstance(extra, Mapping):
        stable["extra"] = {
            key: value for key, value in extra.items() if key not in PER_RUN_EXTRA_FIELDS
        }
    return stable


def _require_hash_fields(payload: Mapping[str, Any], fields: tuple[str, ...], kind: str) -> None:
    missing_fields = [field for field in fields if field not in payload]
    if missing_fields:
        joined_fields = ", ".join(missing_fields)
        raise ValueError(f"{kind} payload missing required hash fields: {joined_fields}")


def canonical_document_hash_payload(document: Mapping[str, Any]) -> dict[str, Any]:
    """Return only the stable document fields used for content hashing."""
    _require_hash_fields(document, DOCUMENT_HASH_FIELDS, "document")

    return {
        "document_id": document["document_id"],
        "text": document["text"],
        "metadata": stable_hash_metadata(document["metadata"]),
        "status": document["status"],
    }


def compute_document_content_hash(document: Mapping[str, Any]) -> str:
    """Compute the content hash for a RAG document.

    The document writer and the document validator both call this function.
    """
    return sha256_payload(canonical_document_hash_payload(document))


def canonical_chunk_hash_payload(chunk: Mapping[str, Any]) -> dict[str, Any]:
    """Return only the stable chunk fields used for chunk hashing."""
    _require_hash_fields(chunk, CHUNK_HASH_FIELDS, "chunk")

    return {
        "chunk_id": chunk["chunk_id"],
        "text": chunk["text"],
        "word_count": chunk["word_count"],
        "metadata": stable_hash_metadata(chunk["metadata"]),
    }


def compute_chunk_hash(chunk: Mapping[str, Any]) -> str:
    """Compute the change hash for a RAG chunk from its stable content."""
    return sha256_payload(canonical_chunk_hash_payload(chunk))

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


def canonical_document_hash_payload(document: Mapping[str, Any]) -> dict[str, Any]:
    """Return only the stable document fields used for content hashing."""
    missing_fields = [field for field in DOCUMENT_HASH_FIELDS if field not in document]
    if missing_fields:
        joined_fields = ", ".join(missing_fields)
        raise ValueError(f"document payload missing required hash fields: {joined_fields}")

    return {
        "document_id": document["document_id"],
        "text": document["text"],
        "metadata": document["metadata"],
        "status": document["status"],
    }


def compute_document_content_hash(document: Mapping[str, Any]) -> str:
    """Compute the deterministic content hash for a generated RAG document."""
    return sha256_payload(canonical_document_hash_payload(document))

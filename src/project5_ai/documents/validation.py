"""Validation contracts and validators for generated RAG documents."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Any

from project5_ai.documents.hashing import (
    compute_document_content_hash,
    is_sha256_hex,
)


class ValidationSeverity(StrEnum):
    """Supported validation issue severities."""

    ERROR = "error"
    WARNING = "warning"


REQUIRED_DOCUMENT_FIELDS = (
    "content_hash",
    "document_id",
    "generated_at",
    "metadata",
    "status",
    "text",
)

REQUIRED_METADATA_FIELDS = (
    "domain_tag",
    "embedding_model",
    "embedding_model_version",
    "event_timestamp",
    "ingestion_timestamp",
    "schema_version",
    "source_document_hash",
    "source_entity",
    "source_id",
    "source_project",
    "source_record_id",
    "source_system",
)

ALLOWED_DOCUMENT_STATUSES = frozenset({"generated", "skipped", "invalid"})
MAX_DOCUMENT_TEXT_LENGTH = 20_000


def _require_non_empty(value: str, field_name: str) -> str:
    normalized = value.strip()
    if not normalized:
        raise ValueError(f"{field_name} must not be empty.")
    return normalized


@dataclass(frozen=True, slots=True)
class DocumentValidationIssue:
    """One validation issue found in a generated RAG document."""

    field: str
    code: str
    message: str
    severity: ValidationSeverity = ValidationSeverity.ERROR

    def __post_init__(self) -> None:
        object.__setattr__(self, "field", _require_non_empty(self.field, "field"))
        object.__setattr__(self, "code", _require_non_empty(self.code, "code"))
        object.__setattr__(self, "message", _require_non_empty(self.message, "message"))

    @property
    def is_error(self) -> bool:
        """Return True when this issue should fail validation."""
        return self.severity is ValidationSeverity.ERROR

    def to_dict(self) -> dict[str, str]:
        """Return this issue as a JSON-serializable dictionary."""
        return {
            "field": self.field,
            "code": self.code,
            "message": self.message,
            "severity": self.severity.value,
        }


@dataclass(frozen=True, slots=True)
class DocumentValidationResult:
    """Validation result for one generated RAG document."""

    document_id: str | None
    issues: Sequence[DocumentValidationIssue] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.document_id is not None:
            object.__setattr__(
                self,
                "document_id",
                _require_non_empty(self.document_id, "document_id"),
            )

        object.__setattr__(self, "issues", tuple(self.issues))

    @property
    def errors(self) -> tuple[DocumentValidationIssue, ...]:
        """Return validation errors."""
        return tuple(issue for issue in self.issues if issue.severity is ValidationSeverity.ERROR)

    @property
    def warnings(self) -> tuple[DocumentValidationIssue, ...]:
        """Return validation warnings."""
        return tuple(issue for issue in self.issues if issue.severity is ValidationSeverity.WARNING)

    @property
    def is_valid(self) -> bool:
        """Return True when validation has no errors."""
        return not self.errors

    def to_dict(self) -> dict[str, Any]:
        """Return this result as a JSON-serializable dictionary."""
        return {
            "document_id": self.document_id,
            "is_valid": self.is_valid,
            "errors": [issue.to_dict() for issue in self.errors],
            "warnings": [issue.to_dict() for issue in self.warnings],
        }


def _issue(field: str, code: str, message: str) -> DocumentValidationIssue:
    return DocumentValidationIssue(field=field, code=code, message=message)


def _is_non_empty_string(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _extract_document_id(document: Mapping[str, Any]) -> str | None:
    document_id = document.get("document_id")
    if _is_non_empty_string(document_id):
        return str(document_id).strip()
    return None


def _validate_timestamp(
    value: object,
    field_name: str,
    issues: list[DocumentValidationIssue],
    *,
    allow_none: bool = False,
) -> None:
    if value is None and allow_none:
        return

    if not isinstance(value, str) or not value.strip():
        issues.append(
            _issue(
                field_name,
                "missing_timestamp",
                f"{field_name} must be a non-empty ISO-8601 timestamp.",
            )
        )
        return

    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        issues.append(
            _issue(
                field_name,
                "invalid_timestamp",
                f"{field_name} must be a valid ISO-8601 timestamp.",
            )
        )
        return

    if parsed.tzinfo is None or parsed.utcoffset() is None:
        issues.append(
            _issue(
                field_name,
                "naive_timestamp",
                f"{field_name} must include timezone information.",
            )
        )


def _validate_required_string_field(
    payload: Mapping[str, Any],
    field_name: str,
    issues: list[DocumentValidationIssue],
    *,
    prefix: str = "",
) -> None:
    full_field_name = f"{prefix}.{field_name}" if prefix else field_name

    if field_name not in payload:
        issues.append(
            _issue(
                full_field_name,
                "missing_required_field",
                f"{full_field_name} is required.",
            )
        )
        return

    if not _is_non_empty_string(payload[field_name]):
        issues.append(
            _issue(
                full_field_name,
                "empty_required_field",
                f"{full_field_name} must be a non-empty string.",
            )
        )


def _validate_metadata(
    metadata: Mapping[str, Any],
    issues: list[DocumentValidationIssue],
) -> None:
    for field_name in REQUIRED_METADATA_FIELDS:
        if field_name in {"event_timestamp", "ingestion_timestamp"}:
            continue
        _validate_required_string_field(metadata, field_name, issues, prefix="metadata")

    if "event_timestamp" not in metadata:
        issues.append(
            _issue(
                "metadata.event_timestamp",
                "missing_required_field",
                "metadata.event_timestamp is required.",
            )
        )
    else:
        _validate_timestamp(
            metadata["event_timestamp"],
            "metadata.event_timestamp",
            issues,
            allow_none=True,
        )

    if "ingestion_timestamp" not in metadata:
        issues.append(
            _issue(
                "metadata.ingestion_timestamp",
                "missing_required_field",
                "metadata.ingestion_timestamp is required.",
            )
        )
    else:
        _validate_timestamp(
            metadata["ingestion_timestamp"],
            "metadata.ingestion_timestamp",
            issues,
        )

    source_hash = metadata.get("source_document_hash")
    if source_hash is not None and not is_sha256_hex(source_hash):
        issues.append(
            _issue(
                "metadata.source_document_hash",
                "invalid_sha256",
                "metadata.source_document_hash must be a lowercase SHA-256 hex digest.",
            )
        )

    pipeline_run_id = metadata.get("pipeline_run_id")
    if pipeline_run_id is not None and not _is_non_empty_string(pipeline_run_id):
        issues.append(
            _issue(
                "metadata.pipeline_run_id",
                "empty_pipeline_run_id",
                "metadata.pipeline_run_id must be non-empty when provided.",
            )
        )

    extra = metadata.get("extra")
    if extra is not None and not isinstance(extra, Mapping):
        issues.append(
            _issue(
                "metadata.extra",
                "invalid_metadata_extra",
                "metadata.extra must be an object when provided.",
            )
        )


def validate_generated_document(document: Mapping[str, Any]) -> DocumentValidationResult:
    """Validate one generated RAG document payload."""
    if not isinstance(document, Mapping):
        return DocumentValidationResult(
            document_id=None,
            issues=[
                _issue(
                    "document",
                    "invalid_document_payload",
                    "document must be a mapping.",
                )
            ],
        )

    issues: list[DocumentValidationIssue] = []
    document_id = _extract_document_id(document)

    for field_name in REQUIRED_DOCUMENT_FIELDS:
        if field_name not in document:
            issues.append(
                _issue(
                    field_name,
                    "missing_required_field",
                    f"{field_name} is required.",
                )
            )

    _validate_required_string_field(document, "document_id", issues)

    if "text" in document:
        text = document["text"]
        if not _is_non_empty_string(text):
            issues.append(
                _issue("text", "empty_text", "text must be a non-empty string.")
            )
        elif len(str(text)) > MAX_DOCUMENT_TEXT_LENGTH:
            issues.append(
                _issue(
                    "text",
                    "text_too_long",
                    f"text must not exceed {MAX_DOCUMENT_TEXT_LENGTH} characters.",
                )
            )

    status = document.get("status")
    if status not in ALLOWED_DOCUMENT_STATUSES:
        issues.append(
            _issue(
                "status",
                "invalid_status",
                "status must be one of: generated, skipped, invalid.",
            )
        )

    if "generated_at" in document:
        _validate_timestamp(document["generated_at"], "generated_at", issues)

    content_hash = document.get("content_hash")
    if not is_sha256_hex(content_hash):
        issues.append(
            _issue(
                "content_hash",
                "invalid_sha256",
                "content_hash must be a lowercase SHA-256 hex digest.",
            )
        )

    metadata = document.get("metadata")
    if not isinstance(metadata, Mapping):
        issues.append(
            _issue(
                "metadata",
                "invalid_metadata",
                "metadata must be an object.",
            )
        )
    else:
        _validate_metadata(metadata, issues)

    can_compare_hash = (
        is_sha256_hex(content_hash)
        and all(
            field_name in document
            for field_name in ("document_id", "text", "metadata", "status")
        )
        and isinstance(metadata, Mapping)
    )

    if can_compare_hash:
        expected_hash = compute_document_content_hash(document)
        if expected_hash != content_hash:
            issues.append(
                _issue(
                    "content_hash",
                    "content_hash_mismatch",
                    "content_hash does not match document_id, text, metadata, and status.",
                )
            )

    return DocumentValidationResult(document_id=document_id, issues=issues)

"""Tests for document validation result contracts."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from project5_ai.documents.validation import (
    DocumentValidationIssue,
    DocumentValidationResult,
    ValidationSeverity,
)


def test_validation_severity_values_are_explicit() -> None:
    assert ValidationSeverity.ERROR == "error"
    assert ValidationSeverity.WARNING == "warning"


def test_validation_issue_serializes_to_dict() -> None:
    issue = DocumentValidationIssue(
        field="metadata.source_record_id",
        code="missing_required_field",
        message="metadata.source_record_id is required.",
    )

    assert issue.is_error is True
    assert issue.to_dict() == {
        "field": "metadata.source_record_id",
        "code": "missing_required_field",
        "message": "metadata.source_record_id is required.",
        "severity": "error",
    }


def test_warning_only_validation_result_remains_valid() -> None:
    result = DocumentValidationResult(
        document_id="ragdoc_001",
        issues=[
            DocumentValidationIssue(
                field="metadata.pipeline_run_id",
                code="optional_field_missing",
                message="pipeline_run_id is recommended for replay lineage.",
                severity=ValidationSeverity.WARNING,
            )
        ],
    )

    assert result.is_valid is True
    assert result.errors == ()
    assert len(result.warnings) == 1
    assert result.to_dict()["is_valid"] is True


def test_error_validation_result_is_invalid() -> None:
    result = DocumentValidationResult(
        document_id="ragdoc_001",
        issues=[
            DocumentValidationIssue(
                field="text",
                code="empty_text",
                message="text must not be empty.",
            )
        ],
    )

    assert result.is_valid is False
    assert len(result.errors) == 1
    assert result.warnings == ()
    assert result.to_dict()["errors"][0]["code"] == "empty_text"


@pytest.mark.parametrize("field_name", ("field", "code", "message"))
def test_validation_issue_rejects_empty_required_fields(field_name: str) -> None:
    values = {
        "field": "text",
        "code": "empty_text",
        "message": "text must not be empty.",
    }
    values[field_name] = "   "

    with pytest.raises(ValueError, match=f"{field_name} must not be empty"):
        DocumentValidationIssue(**values)


def test_validation_result_rejects_blank_document_id() -> None:
    with pytest.raises(ValueError, match="document_id must not be empty"):
        DocumentValidationResult(document_id="   ")


def test_validation_result_allows_missing_document_id_for_malformed_payloads() -> None:
    result = DocumentValidationResult(
        document_id=None,
        issues=[
            DocumentValidationIssue(
                field="json",
                code="invalid_json",
                message="input line is not valid JSON.",
            )
        ],
    )

    assert result.document_id is None
    assert result.is_valid is False


def test_validation_result_is_immutable() -> None:
    result = DocumentValidationResult(document_id="ragdoc_001")

    with pytest.raises(FrozenInstanceError):
        result.document_id = "changed"  # type: ignore[misc]

"""The repository name in an answer is grounded as the stored source_project is.

The mock answer names the source by its repository name. A record written by
the generic template holds only the stored value (project2, project4, ...),
so the validator counts the repository name of the record's source_project as
generic metadata: supported, never record-specific.
"""

from __future__ import annotations

import pytest

from project5_ai.display_names import repository_name
from project5_ai.documents.templates import render_source_record_text
from project5_ai.llm import LlmGenerationRequest, LlmMessage, LlmRole, MockLlmProvider
from project5_ai.llm.answer_validation import (
    OUTCOME_REJECTED,
    OUTCOME_SUPPORTED,
    validate_generated_answer,
)
from project5_ai.llm.prompts import RetrievedEvidenceForPrompt

# Records that no specialised template renders, so their text is the generic
# "Source record X from project.system.entity" form, without a repository name.
GENERIC_RECORDS = (
    ("project2", "warehouse", "orders", "ord_000123", "orders"),
    ("project3", "warehouse", "dim_customer", "cust_004512", "customer_dimension"),
    ("project1", "local_file", "campaigns", "cmp_000031", "campaigns"),
    ("project4", "postgresql", "feature_store", "feat_000077", "feature_store"),
)


def generic_record(
    source_project: str,
    source_system: str,
    source_entity: str,
    source_record_id: str,
    domain_tag: str,
) -> RetrievedEvidenceForPrompt:
    record = {
        "source_project": source_project,
        "source_system": source_system,
        "source_entity": source_entity,
        "source_record_id": source_record_id,
        "domain_tag": domain_tag,
        "event_timestamp": "2026-11-15T05:00:50+00:00",
        "text": "Synthetic record for the grounding test.",
        "payload": {"value": 1},
    }
    return RetrievedEvidenceForPrompt(
        document_id=f"chunk_ragdoc_{source_project}_{source_entity}_{source_record_id}_0000",
        text=render_source_record_text(record),
        citation="[1]",
        score=0.5,
        metadata={
            "source_project": source_project,
            "source_system": source_system,
            "source_entity": source_entity,
            "source_record_id": source_record_id,
            "domain_tag": domain_tag,
            "schema_version": f"{source_project}.integration.v1",
        },
    )


def mock_answer(evidence: RetrievedEvidenceForPrompt) -> str:
    """Return the mock answer for one record, with the reference the prompt builder writes."""
    reference = {"citation": evidence.citation, "document_id": evidence.document_id}
    for key in ("source_project", "source_system", "source_entity", "source_record_id"):
        reference[key] = evidence.metadata[key]
    request = LlmGenerationRequest(
        request_id="req_repository_name",
        prompt_version="grounded_answer_v006",
        messages=(LlmMessage(role=LlmRole.USER, content="Question: which record?"),),
        metadata={"evidence_references": [reference]},
    )
    return MockLlmProvider().generate(request).content


@pytest.mark.parametrize("fields", GENERIC_RECORDS, ids=[fields[0] for fields in GENERIC_RECORDS])
def test_the_mock_answer_over_a_generic_template_record_is_supported(
    fields: tuple[str, str, str, str, str],
) -> None:
    evidence = generic_record(*fields)
    name = repository_name(fields[0])
    answer = mock_answer(evidence)

    result = validate_generated_answer(answer=answer, evidence=[evidence])

    assert evidence.text.startswith(f"Source record {fields[3]} from {fields[0]}.")
    assert name not in evidence.text
    assert answer == (
        "Mock grounded answer: Highest-ranked evidence identifies source record "
        f"{fields[3]} from {name}. [1]"
    )
    assert result.outcome == OUTCOME_SUPPORTED
    assert result.unsupported_reasons == ()


@pytest.mark.parametrize("fields", GENERIC_RECORDS, ids=[fields[0] for fields in GENERIC_RECORDS])
def test_the_repository_name_alone_is_not_record_specific(
    fields: tuple[str, str, str, str, str],
) -> None:
    evidence = generic_record(*fields)
    answer = f"The record comes from {repository_name(fields[0])} [1]."

    result = validate_generated_answer(answer=answer, evidence=[evidence])

    assert result.outcome == OUTCOME_REJECTED
    assert result.unsupported_reasons == ("no_specific_support:[1]",)


def test_the_repository_name_of_another_source_project_is_not_supported() -> None:
    evidence = generic_record(*GENERIC_RECORDS[0])
    answer = "Record ord_000123 comes from ML-Pipeline-Anomaly-Detection [1]."

    result = validate_generated_answer(answer=answer, evidence=[evidence])

    assert result.outcome == OUTCOME_REJECTED
    assert result.unsupported_reasons == ("unsupported_name:[1]",)

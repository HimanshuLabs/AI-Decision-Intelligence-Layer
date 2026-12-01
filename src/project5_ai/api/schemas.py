"""Pydantic contracts for the AI-Decision-Intelligence-Layer retrieval API.

These models define the external API boundary only. They do not execute
retrieval, routing, reranking, indexing, LLM generation, or persistence.
"""

from __future__ import annotations

import unicodedata
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

SearchMode = Literal["vector", "keyword", "hybrid"]
ApiStatus = Literal["ok", "empty", "error"]
AnswerProvider = Literal["mock", "ollama", "extractive"]
AnswerStatus = Literal["ok", "insufficient_evidence", "error"]


def _normalize_non_empty(value: str, field_name: str) -> str:
    normalized = value.strip()
    if not normalized:
        raise ValueError(f"{field_name} must not be empty.")
    return normalized


QUERY_MAX_LENGTH = 2000
_SPACE_LIKE_CHARACTERS = frozenset("\t\n\r\x0b\x0c\u2028\u2029")
_REFUSED_CATEGORIES = frozenset({"Cc", "Cs", "Cf"})


def _reject_surrogates(value: str, field_name: str) -> str:
    if any(unicodedata.category(character) == "Cs" for character in value):
        raise ValueError(f"{field_name} must not contain control characters.")
    return value


def _reject_control_characters(value: str, field_name: str) -> str:
    """Refuse control characters (Cc), surrogate code points (Cs) and format characters (Cf).

    A format character is invisible: a zero-width space, a joiner, a bidirectional
    mark or override, a soft hyphen. Inside a word it silently splits the search
    terms, and a bidirectional override can make the text display differently.
    """
    if any(unicodedata.category(character) in _REFUSED_CATEGORIES for character in value):
        raise ValueError(f"{field_name} must not contain control characters.")
    return value


def _normalize_query(value: str) -> str:
    """Turn line breaks and tabs into spaces and reject every other control character."""
    spaced = "".join(
        " " if character in _SPACE_LIKE_CHARACTERS else character for character in value
    )
    return _normalize_non_empty(_reject_control_characters(spaced, "query"), "query")


class ApiMetadataFilters(BaseModel):
    """Metadata filters accepted by retrieval API requests."""

    model_config = ConfigDict(extra="forbid")

    source_project: str | None = None
    source_system: str | None = None
    source_entity: str | None = None
    domain_tag: str | None = None
    schema_version: str | None = None
    security_classification: str | None = None
    event_timestamp_start: datetime | None = None
    event_timestamp_end: datetime | None = None

    @field_validator(
        "source_project",
        "source_system",
        "source_entity",
        "domain_tag",
        "schema_version",
        "security_classification",
    )
    @classmethod
    def validate_optional_string(cls, value: str | None) -> str | None:
        """Reject blank strings while allowing omitted filters."""
        if value is None:
            return None
        return _normalize_non_empty(
            _reject_control_characters(value, "metadata filter"),
            "metadata filter",
        )


class DocumentSearchRequest(BaseModel):
    """Request body for document/chunk search."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(..., min_length=1, max_length=QUERY_MAX_LENGTH)
    top_k: int = Field(default=5, ge=1, le=50)
    mode: SearchMode = "hybrid"
    filters: ApiMetadataFilters = Field(default_factory=ApiMetadataFilters)
    rerank: bool = True
    debug: bool = False

    @field_validator("query", mode="before")
    @classmethod
    def refuse_surrogates_in_query(cls, value: Any) -> Any:
        """Refuse surrogate code points with the same error as control characters.

        This runs before the length check, which cannot read such a string.
        """
        if isinstance(value, str):
            return _reject_surrogates(value, "query")
        return value

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        """Normalize query text. Line breaks become spaces; control characters are refused."""
        return _normalize_query(value)


class RetrieveRequest(DocumentSearchRequest):
    """Request body for retrieval endpoint.

    This currently mirrors document search, but stays separate so later
    answer-generation fields can be added without breaking /documents/search.
    """

    min_score: float | None = Field(default=None, ge=0.0, le=1.0)


class AnswerRequest(RetrieveRequest):
    """Request body for grounded answer generation.

    The answer endpoint will retrieve evidence first, then generate from that
    evidence using an optional configured LLM provider.
    """

    llm_provider: AnswerProvider = "mock"
    include_evidence: bool = True


class ApiCitation(BaseModel):
    """Source citation for a retrieved chunk."""

    model_config = ConfigDict(extra="forbid")

    document_id: str
    source_project: str | None = None
    source_system: str | None = None
    source_entity: str | None = None
    source_record_id: str | None = None
    chunk_hash: str | None = None
    event_timestamp: datetime | None = None

    @field_validator("document_id")
    @classmethod
    def validate_document_id(cls, value: str) -> str:
        """Reject blank document IDs."""
        return _normalize_non_empty(value, "document_id")


class RetrievedDocument(BaseModel):
    """Retrieved evidence returned by search and retrieval endpoints."""

    model_config = ConfigDict(extra="forbid")

    document_id: str
    text: str
    score: float
    metadata: dict[str, Any] = Field(default_factory=dict)
    citation: ApiCitation
    rerank_score: float | None = None
    rerank_explanation: dict[str, Any] | None = None
    query_term_coverage: float | None = Field(default=None, ge=0.0, le=1.0)

    @field_validator("document_id")
    @classmethod
    def validate_document_id(cls, value: str) -> str:
        """Reject blank document IDs."""
        return _normalize_non_empty(value, "document_id")

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str) -> str:
        """Reject blank retrieved evidence text."""
        return _normalize_non_empty(value, "text")


class ApiTrace(BaseModel):
    """Debug trace returned when request debug mode is enabled."""

    model_config = ConfigDict(extra="forbid")

    request_id: str
    trace_id: str
    route: str | None = None
    search_mode: SearchMode
    reranked: bool
    latency_ms: float | None = Field(default=None, ge=0.0)
    details: dict[str, Any] = Field(default_factory=dict)

    @field_validator("request_id", "trace_id")
    @classmethod
    def validate_ids(cls, value: str) -> str:
        """Reject blank request and trace IDs."""
        return _normalize_non_empty(value, "trace identifier")


class DocumentSearchResponse(BaseModel):
    """Response body for document/chunk search."""

    model_config = ConfigDict(extra="forbid")

    status: ApiStatus
    query: str
    request_id: str
    trace_id: str
    total_results: int = Field(ge=0)
    results: list[RetrievedDocument]
    debug_trace: ApiTrace | None = None

    @field_validator("query", "request_id", "trace_id")
    @classmethod
    def validate_required_strings(cls, value: str) -> str:
        """Reject blank response identifiers."""
        return _normalize_non_empty(value, "response field")


class RetrieveResponse(DocumentSearchResponse):
    """Response body for retrieval endpoint."""


class AnswerResponse(RetrieveResponse):
    """Response body for grounded answer generation.

    The inherited status/total_results/results fields describe retrieval.
    answer_status describes the generation outcome.
    """

    answer_status: AnswerStatus
    answer: str
    evidence_count: int = Field(ge=0)
    citations: list[str] = Field(default_factory=list)
    available_citations: list[str] = Field(default_factory=list)
    provider_name: str | None = None
    model_name: str | None = None
    model_version: str | None = None
    prompt_version: str | None = None
    finish_reason: str | None = None
    usage: dict[str, int] = Field(default_factory=dict)
    generation_latency_ms: float | None = Field(default=None, ge=0.0)
    answer_metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("answer")
    @classmethod
    def validate_answer(cls, value: str) -> str:
        """Reject blank answer text."""
        return _normalize_non_empty(value, "answer")

    @field_validator(
        "provider_name",
        "model_name",
        "model_version",
        "prompt_version",
        "finish_reason",
    )
    @classmethod
    def validate_optional_answer_string(cls, value: str | None) -> str | None:
        """Reject blank optional answer metadata fields."""
        if value is None:
            return None
        return _normalize_non_empty(value, "answer metadata field")

    @field_validator("citations", "available_citations")
    @classmethod
    def validate_citations(cls, value: list[str]) -> list[str]:
        """Reject blank citation labels."""
        return [_normalize_non_empty(citation, "citation") for citation in value]

    @field_validator("usage")
    @classmethod
    def validate_usage(cls, value: dict[str, int]) -> dict[str, int]:
        """Reject negative or malformed usage counters."""
        validated: dict[str, int] = {}

        for key, count in value.items():
            normalized_key = _normalize_non_empty(str(key), "usage key")
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                raise ValueError("usage values must be non-negative integers.")
            validated[normalized_key] = count

        return validated


class HealthResponse(BaseModel):
    """Liveness response of the retrieval API.

    It says the process is up and nothing about the index; see
    ReadinessResponse. environment is what the process was started with.
    api_port is the port of the socket that received the request, or null when
    the server does not say.
    """

    model_config = ConfigDict(extra="forbid")

    service: str = "project5-retrieval-api"
    status: Literal["ok"] = "ok"
    version: str
    environment: str = "local"
    api_port: int | None = Field(default=None, ge=1, le=65535)


class ReadinessResponse(BaseModel):
    """Whether the API can answer a search with documents.

    reason is a fixed code and message is the fixed sentence for it. Neither
    carries a path or the text of an error.
    """

    model_config = ConfigDict(extra="forbid")

    status: Literal["ready", "not_ready"]
    reason: Literal[
        "ok",
        "index_missing",
        "index_empty",
        "index_inconsistent",
        "index_unreadable",
    ]
    message: str


class IndexStatusResponse(BaseModel):
    """Index status response for local vector index visibility."""

    model_config = ConfigDict(extra="forbid")

    status: ApiStatus
    index_name: str
    backend: str
    document_count: int = Field(ge=0)
    embedding_model: str | None = None
    embedding_model_version: str | None = None
    last_updated_at: datetime | None = None



class IndexSourceRead(BaseModel):
    """How the read of one source went when its records were last indexed.

    slice_limit is the most records a bounded read takes, or null for a source
    read in full. truncated is true when the source held more records than
    were read. A source with no entry is one whose read is not known.
    """

    model_config = ConfigDict(extra="forbid")

    records_read: int = Field(ge=0)
    slice_limit: int | None = Field(default=None, ge=1)
    truncated: bool


class IndexBatchRunSourceRead(IndexSourceRead):
    """The read of a source taken from one batch run: the ML-Pipeline-Anomaly-Detection predictions.

    batch_run_id names the run, or is null when the source held no batch run.
    selection_row_count is how many records the selection of that run matched
    before the slice limit.
    """

    batch_run_id: str | None
    selection_row_count: int = Field(ge=0)


class IndexSummaryResponse(BaseModel):
    """Safe browser-facing summary of local vector-index metadata.

    This model intentionally excludes local filesystem paths, source input
    paths, raw vectors, raw index files, prompt content, and per-document
    watermark state.
    """

    model_config = ConfigDict(extra="forbid")

    status: ApiStatus
    index_name: str
    backend: str
    collection_name: str | None = None
    index_version: str | None = None
    document_count: int = Field(ge=0)
    vector_count: int = Field(ge=0)
    embedding_dimension: int | None = Field(default=None, ge=1)
    vector_dtype: str | None = None
    embedding_model: str | None = None
    embedding_model_version: str | None = None
    input_sha256: str | None = None
    index_updated_at: str | None = None
    watermark_state_version: str | None = None
    watermarks_updated_at: str | None = None
    high_watermark_count: int = Field(ge=0)
    high_watermarks: dict[str, str] = Field(default_factory=dict)
    source_reads: dict[str, IndexBatchRunSourceRead | IndexSourceRead] = Field(
        default_factory=dict
    )


class ApiErrorResponse(BaseModel):
    """Structured API error response."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["error"] = "error"
    request_id: str
    trace_id: str
    error_code: str
    message: str

    @field_validator("request_id", "trace_id", "error_code", "message")
    @classmethod
    def validate_error_strings(cls, value: str) -> str:
        """Reject blank error fields."""
        return _normalize_non_empty(value, "error field")

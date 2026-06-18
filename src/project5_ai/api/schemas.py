"""Pydantic contracts for the Project 5 retrieval API.

These models define the external API boundary only. They do not execute
retrieval, routing, reranking, indexing, LLM generation, or persistence.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

SearchMode = Literal["vector", "keyword", "hybrid"]
ApiStatus = Literal["ok", "empty", "error"]


def _normalize_non_empty(value: str, field_name: str) -> str:
    normalized = value.strip()
    if not normalized:
        raise ValueError(f"{field_name} must not be empty.")
    return normalized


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
        return _normalize_non_empty(value, "metadata filter")


class DocumentSearchRequest(BaseModel):
    """Request body for document/chunk search."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=50)
    mode: SearchMode = "hybrid"
    filters: ApiMetadataFilters = Field(default_factory=ApiMetadataFilters)
    rerank: bool = True
    debug: bool = False

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        """Normalize and validate query text."""
        return _normalize_non_empty(value, "query")


class RetrieveRequest(DocumentSearchRequest):
    """Request body for retrieval endpoint.

    This currently mirrors document search, but stays separate so later
    answer-generation fields can be added without breaking /documents/search.
    """

    min_score: float | None = Field(default=None, ge=0.0, le=1.0)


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


class HealthResponse(BaseModel):
    """Health response for the retrieval API."""

    model_config = ConfigDict(extra="forbid")

    service: str = "project5-retrieval-api"
    status: Literal["ok"] = "ok"
    version: str
    environment: str = "local"
    api_port: int = 8005


class IndexStatusResponse(BaseModel):
    """Index status response for local vector index visibility."""

    model_config = ConfigDict(extra="forbid")

    status: ApiStatus
    index_name: str
    backend: str
    index_path: str
    document_count: int = Field(ge=0)
    embedding_model: str | None = None
    embedding_model_version: str | None = None
    last_updated_at: datetime | None = None


class MetricsPlaceholderResponse(BaseModel):
    """Placeholder response until Prometheus metrics are implemented."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["not_implemented"] = "not_implemented"
    message: str = "Metrics endpoint placeholder. Prometheus integration is planned later."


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

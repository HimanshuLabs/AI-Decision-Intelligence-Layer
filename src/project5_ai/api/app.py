"""FastAPI application shell for the Project 5 retrieval API."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI

from project5_ai.api.dependencies import ApiRequestContext, get_request_context
from project5_ai.api.schemas import (
    ApiTrace,
    DocumentSearchRequest,
    DocumentSearchResponse,
    HealthResponse,
    IndexStatusResponse,
)

API_VERSION = "0.1.0"
DEFAULT_INDEX_NAME = "project5_local"
DEFAULT_INDEX_BACKEND = "numpy_local"
DEFAULT_INDEX_PATH = Path("data/generated/vector_index")


def _read_first_jsonl_record(path: Path) -> dict[str, Any] | None:
    """Read the first non-empty JSONL record from a file."""
    if not path.exists():
        return None

    with path.open("r", encoding="utf-8") as file:
        for line in file:
            normalized = line.strip()
            if normalized:
                payload = json.loads(normalized)
                if isinstance(payload, dict):
                    return payload

    return None


def _count_jsonl_records(path: Path) -> int:
    """Count non-empty JSONL records."""
    if not path.exists():
        return 0

    with path.open("r", encoding="utf-8") as file:
        return sum(1 for line in file if line.strip())


def build_index_status(
    *,
    index_path: Path = DEFAULT_INDEX_PATH,
    index_name: str = DEFAULT_INDEX_NAME,
    backend: str = DEFAULT_INDEX_BACKEND,
) -> IndexStatusResponse:
    """Build local vector index status from index artifacts."""
    documents_path = index_path / "documents.jsonl"
    document_count = _count_jsonl_records(documents_path)
    first_record = _read_first_jsonl_record(documents_path) or {}

    metadata = first_record.get("metadata", {})
    if not isinstance(metadata, dict):
        metadata = {}

    embedding_model = metadata.get("embedding_model") or first_record.get("embedding_model")
    embedding_model_version = metadata.get("embedding_model_version") or first_record.get(
        "embedding_model_version"
    )

    return IndexStatusResponse(
        status="ok" if document_count > 0 else "empty",
        index_name=index_name,
        backend=backend,
        index_path=str(index_path),
        document_count=document_count,
        embedding_model=embedding_model if isinstance(embedding_model, str) else None,
        embedding_model_version=(
            embedding_model_version if isinstance(embedding_model_version, str) else None
        ),
    )


def build_empty_document_search_response(
    *,
    request: DocumentSearchRequest,
    context: ApiRequestContext,
) -> DocumentSearchResponse:
    """Build a traceable empty document search response.

    This is the HTTP contract boundary only. Retrieval execution is wired in a
    later checkpoint after endpoint behavior is proven.
    """
    debug_trace = None
    if request.debug:
        debug_trace = ApiTrace(
            request_id=context.request_id,
            trace_id=context.trace_id,
            route="vector_search",
            search_mode=request.mode,
            reranked=request.rerank,
            latency_ms=None,
            details={
                "implementation": "contract_only",
                "filters": request.filters.model_dump(mode="json", exclude_none=True),
                "top_k": request.top_k,
            },
        )

    return DocumentSearchResponse(
        status="empty",
        query=request.query,
        request_id=context.request_id,
        trace_id=context.trace_id,
        total_results=0,
        results=[],
        debug_trace=debug_trace,
    )


def create_app(index_path: Path = DEFAULT_INDEX_PATH) -> FastAPI:
    """Create the Project 5 retrieval API application."""
    app = FastAPI(
        title="Project 5 Retrieval API",
        description=(
            "Local-first retrieval API for the Project 5 AI Decision "
            "Intelligence Layer."
        ),
        version=API_VERSION,
    )

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        """Return API health status."""
        return HealthResponse(version=API_VERSION)

    @app.get("/index/status", response_model=IndexStatusResponse)
    def index_status() -> IndexStatusResponse:
        """Return local vector index status."""
        return build_index_status(index_path=index_path)

    @app.post("/documents/search", response_model=DocumentSearchResponse)
    def documents_search(
        request: DocumentSearchRequest,
        context: Annotated[ApiRequestContext, Depends(get_request_context)],
    ) -> DocumentSearchResponse:
        """Return document search results.

        Current implementation validates the API contract and returns empty
        evidence. Actual retrieval execution is added in a later checkpoint.
        """
        return build_empty_document_search_response(
            request=request,
            context=context,
        )

    return app


app = create_app()

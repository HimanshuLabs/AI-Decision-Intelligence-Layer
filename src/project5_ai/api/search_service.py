"""Local document search service for the retrieval API.

This adapter uses the already validated local search CLI as the first API
execution backend. It keeps the HTTP layer thin while preserving the existing
hybrid retrieval, metadata filtering, and reranking behavior.

A future checkpoint can refactor the CLI internals into a shared in-process
service. For now, this keeps behavior aligned with the proven command-line
retrieval path.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from project5_ai.api.dependencies import ApiRequestContext
from project5_ai.api.schemas import (
    ApiCitation,
    ApiTrace,
    DocumentSearchRequest,
    DocumentSearchResponse,
    RetrievedDocument,
)

DEFAULT_INDEX_PATH = Path("data/generated/vector_index")
DEFAULT_SEARCH_SCRIPT = Path("scripts/search_vector_index.py")
DEFAULT_SEARCH_TIMEOUT_SECONDS = 15.0


class DocumentSearchServiceError(RuntimeError):
    """Raised when local document search cannot complete."""


@dataclass(frozen=True, slots=True)
class SearchCommandResult:
    """Completed local search command result."""

    returncode: int
    stdout: str
    stderr: str


SearchCommandRunner = Callable[[Sequence[str], float], SearchCommandResult]


def run_search_command(
    command: Sequence[str],
    timeout_seconds: float,
) -> SearchCommandResult:
    """Run the local search command without invoking a shell."""
    try:
        completed = subprocess.run(
            list(command),
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired as exc:
        raise DocumentSearchServiceError(
            f"local document search timed out after {timeout_seconds:.1f} seconds."
        ) from exc

    return SearchCommandResult(
        returncode=completed.returncode,
        stdout=completed.stdout,
        stderr=completed.stderr,
    )


def _append_optional_arg(args: list[str], flag: str, value: str | None) -> None:
    """Append a CLI flag/value pair when the value is present."""
    if value is not None:
        normalized = value.strip()
        if normalized:
            args.extend([flag, normalized])


def build_search_command(
    *,
    request: DocumentSearchRequest,
    index_path: Path = DEFAULT_INDEX_PATH,
    search_script: Path = DEFAULT_SEARCH_SCRIPT,
) -> list[str]:
    """Build command arguments for the local search CLI."""
    filters = request.filters

    command = [
        sys.executable,
        str(search_script),
        "--index-dir",
        str(index_path),
        "--query",
        request.query,
        "--top-k",
        str(request.top_k),
        "--mode",
        request.mode,
    ]

    if request.rerank:
        command.append("--rerank")

    _append_optional_arg(command, "--source-project", filters.source_project)
    _append_optional_arg(command, "--source-system", filters.source_system)
    _append_optional_arg(command, "--source-table", filters.source_entity)
    _append_optional_arg(command, "--domain-tag", filters.domain_tag)
    _append_optional_arg(command, "--schema-version", filters.schema_version)
    _append_optional_arg(command, "--security-classification", filters.security_classification)

    if filters.event_timestamp_start is not None:
        command.extend(
            [
                "--event-timestamp-start",
                filters.event_timestamp_start.isoformat(),
            ]
        )

    if filters.event_timestamp_end is not None:
        command.extend(
            [
                "--event-timestamp-end",
                filters.event_timestamp_end.isoformat(),
            ]
        )

    return command


def parse_search_records(stdout: str) -> list[dict[str, Any]]:
    """Parse JSON result records from local search CLI stdout."""
    records: list[dict[str, Any]] = []

    for line in stdout.splitlines():
        normalized = line.strip()
        if not normalized.startswith("{"):
            continue

        payload = json.loads(normalized)
        if not isinstance(payload, dict):
            raise DocumentSearchServiceError("local search emitted a non-object JSON line.")

        records.append(payload)

    return records


def _coerce_score(record: dict[str, Any]) -> float:
    """Return the best available score from a local search record."""
    for field_name in ("score", "rerank_score", "fused_score", "vector_score", "keyword_score"):
        value = record.get(field_name)
        if value is not None:
            return float(value)

    raise DocumentSearchServiceError(
        f"local search result missing score field for document_id={record.get('document_id')!r}."
    )


def _coerce_optional_float(value: Any) -> float | None:
    """Coerce an optional numeric value to float."""
    if value is None:
        return None
    return float(value)


def _coerce_optional_datetime(value: Any) -> datetime | None:
    """Coerce an optional ISO-8601 timestamp into a datetime."""
    if value is None:
        return None

    if isinstance(value, datetime):
        return value

    if isinstance(value, str) and value.strip():
        return datetime.fromisoformat(value)

    return None


def record_to_retrieved_document(record: dict[str, Any]) -> RetrievedDocument:
    """Convert one local search record to the public API evidence schema."""
    document_id = record.get("document_id")
    text = record.get("text")
    metadata = record.get("metadata")

    if not isinstance(document_id, str) or not document_id.strip():
        raise DocumentSearchServiceError("local search result missing document_id.")

    if not isinstance(text, str) or not text.strip():
        raise DocumentSearchServiceError(f"local search result missing text: {document_id}.")

    if not isinstance(metadata, dict):
        raise DocumentSearchServiceError(
            f"local search result missing metadata object: {document_id}."
        )

    rerank_explanation = record.get("rerank_explanation")
    if rerank_explanation is not None and not isinstance(rerank_explanation, dict):
        rerank_explanation = None

    return RetrievedDocument(
        document_id=document_id,
        text=text,
        score=_coerce_score(record),
        metadata=metadata,
        citation=ApiCitation(
            document_id=document_id,
            source_project=metadata.get("source_project"),
            source_system=metadata.get("source_system"),
            source_entity=metadata.get("source_entity"),
            source_record_id=metadata.get("source_record_id"),
            chunk_hash=metadata.get("chunk_hash"),
            event_timestamp=_coerce_optional_datetime(metadata.get("event_timestamp")),
        ),
        rerank_score=_coerce_optional_float(record.get("rerank_score")),
        rerank_explanation=rerank_explanation,
    )


def search_documents_with_local_index(
    *,
    request: DocumentSearchRequest,
    context: ApiRequestContext,
    index_path: Path = DEFAULT_INDEX_PATH,
    search_script: Path = DEFAULT_SEARCH_SCRIPT,
    timeout_seconds: float = DEFAULT_SEARCH_TIMEOUT_SECONDS,
    command_runner: SearchCommandRunner = run_search_command,
) -> DocumentSearchResponse:
    """Search local vector index and return API response schema."""
    command = build_search_command(
        request=request,
        index_path=index_path,
        search_script=search_script,
    )

    started_at = time.perf_counter()
    result = command_runner(command, timeout_seconds)
    latency_ms = (time.perf_counter() - started_at) * 1000

    if result.returncode != 0:
        stderr = result.stderr.strip() or "local search failed without stderr."
        raise DocumentSearchServiceError(stderr)

    records = parse_search_records(result.stdout)
    documents = [record_to_retrieved_document(record) for record in records]

    debug_trace = None
    if request.debug:
        debug_trace = ApiTrace(
            request_id=context.request_id,
            trace_id=context.trace_id,
            route="vector_search",
            search_mode=request.mode,
            reranked=request.rerank,
            latency_ms=latency_ms,
            details={
                "implementation": "local_cli_adapter",
                "index_path": str(index_path),
                "filters": request.filters.model_dump(mode="json", exclude_none=True),
                "top_k": request.top_k,
                "result_count": len(documents),
            },
        )

    return DocumentSearchResponse(
        status="ok" if documents else "empty",
        query=request.query,
        request_id=context.request_id,
        trace_id=context.trace_id,
        total_results=len(documents),
        results=documents,
        debug_trace=debug_trace,
    )

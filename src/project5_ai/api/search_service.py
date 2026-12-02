"""Local document search service for the retrieval API.

This adapter runs the local search script as a subprocess and converts its
output into the public API schema.

Rules this module keeps:

- Every value is passed to the script as one --name=value argument, so no
  request text can be read as an option.
- The script is run with --json. Its whole output must be one JSON document
  with the expected schema version. Anything else is a search failure.
- Every failure is a DocumentSearchServiceError. The text of that error is one
  of two fixed sentences. The detail is kept apart for the server log.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from project5_ai.api.dependencies import ApiRequestContext
from project5_ai.api.question_resolution import resolve_question
from project5_ai.api.schemas import (
    ApiCitation,
    ApiTrace,
    DocumentSearchRequest,
    DocumentSearchResponse,
    RetrievedDocument,
)
from project5_ai.retrieval.search_protocol import (
    SEARCH_EXIT_INDEX_INCONSISTENT,
    SEARCH_EXIT_INDEX_MISSING,
    SEARCH_OUTPUT_SCHEMA_VERSION,
    SEARCH_RESULT_COVERAGE_KEY,
)

DEFAULT_INDEX_PATH = Path("data/generated/vector_index")
DEFAULT_SEARCH_SCRIPT = Path("scripts/search_vector_index.py")
DEFAULT_SEARCH_TIMEOUT_SECONDS = 15.0
INDEX_NOT_AVAILABLE_MESSAGE = "The search index is not available."
SEARCH_NOT_COMPLETED_MESSAGE = "Search could not be completed."


class SearchFailureReason(StrEnum):
    """Why a search could not complete. Safe to log and to put in audit records."""

    TIMEOUT = "timeout"
    INDEX_UNAVAILABLE = "index_unavailable"
    INDEX_INCONSISTENT = "index_inconsistent"
    SEARCH_FAILED = "search_failed"
    MALFORMED_OUTPUT = "malformed_output"


_INDEX_REASONS = frozenset(
    {SearchFailureReason.INDEX_UNAVAILABLE, SearchFailureReason.INDEX_INCONSISTENT}
)
_REASON_BY_EXIT_CODE = {
    SEARCH_EXIT_INDEX_MISSING: SearchFailureReason.INDEX_UNAVAILABLE,
    SEARCH_EXIT_INDEX_INCONSISTENT: SearchFailureReason.INDEX_INCONSISTENT,
}


class DocumentSearchServiceError(RuntimeError):
    """Raised when local document search cannot complete.

    str() of this error is always one of two fixed sentences, so it is safe to
    send to a client. The detail may hold paths and command output and is for
    the server log only.
    """

    def __init__(
        self,
        detail: str = "",
        *,
        reason: SearchFailureReason | str = SearchFailureReason.SEARCH_FAILED,
    ) -> None:
        self.reason = SearchFailureReason(reason)
        self.detail = detail
        super().__init__(self.public_message)

    @property
    def public_message(self) -> str:
        """Return the fixed sentence a client may see."""
        if self.reason in _INDEX_REASONS:
            return INDEX_NOT_AVAILABLE_MESSAGE
        return SEARCH_NOT_COMPLETED_MESSAGE


def _malformed(detail: str) -> DocumentSearchServiceError:
    return DocumentSearchServiceError(detail, reason=SearchFailureReason.MALFORMED_OUTPUT)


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
            f"search timed out after {timeout_seconds:.1f} seconds.",
            reason=SearchFailureReason.TIMEOUT,
        ) from exc
    except (OSError, ValueError) as exc:
        raise DocumentSearchServiceError(
            f"search command could not be started: {type(exc).__name__}.",
        ) from exc

    return SearchCommandResult(
        returncode=completed.returncode,
        stdout=completed.stdout,
        stderr=completed.stderr,
    )


def _option(flag: str, value: object) -> str:
    """Return one --name=value argument. The value can never be read as an option."""
    return f"{flag}={value}"


def _append_optional_arg(args: list[str], flag: str, value: str | None) -> None:
    """Append one --name=value argument when the value is present."""
    if value is not None:
        normalized = value.strip()
        if normalized:
            args.append(_option(flag, normalized))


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
        "--json",
        _option("--index-dir", index_path),
        _option("--query", request.query),
        _option("--top-k", request.top_k),
        _option("--mode", request.mode),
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
        command.append(
            _option("--event-timestamp-start", filters.event_timestamp_start.isoformat())
        )

    if filters.event_timestamp_end is not None:
        command.append(
            _option("--event-timestamp-end", filters.event_timestamp_end.isoformat())
        )

    return command


def _refuse_json_constant(name: str) -> Any:
    """Refuse NaN, Infinity and -Infinity, which are not JSON."""
    raise ValueError(f"JSON constant {name} is not allowed.")


def parse_search_records(stdout: str) -> list[dict[str, Any]]:
    """Parse the one JSON document that the search script prints with --json.

    The constants NaN, Infinity and -Infinity are refused wherever they appear.
    """
    try:
        payload = json.loads(stdout, parse_constant=_refuse_json_constant)
    except ValueError as exc:
        raise _malformed("search output is not one JSON document.") from exc

    if not isinstance(payload, dict):
        raise _malformed("search output is not a JSON object.")

    if payload.get("schema_version") != SEARCH_OUTPUT_SCHEMA_VERSION:
        raise _malformed("search output has an unexpected schema version.")

    results = payload.get("results")
    if not isinstance(results, list) or not all(isinstance(item, dict) for item in results):
        raise _malformed("search output results must be a list of objects.")

    if payload.get("result_count") != len(results):
        raise _malformed("search output result_count does not match its results.")

    return results


def _coerce_score(record: dict[str, Any]) -> float:
    """Return the best available score from a local search record."""
    for field_name in ("score", "rerank_score", "fused_score", "vector_score", "keyword_score"):
        value = record.get(field_name)
        if value is not None:
            score = float(value)
            if not math.isfinite(score):
                raise _malformed(f"search result has a non-finite {field_name}.")
            return score

    raise _malformed("search result is missing a score field.")


def _coerce_optional_float(value: Any) -> float | None:
    """Coerce an optional numeric value to a finite float."""
    if value is None:
        return None
    number = float(value)
    if not math.isfinite(number):
        raise _malformed("search result has a non-finite optional score.")
    return number


def _coerce_coverage(record: dict[str, Any]) -> float:
    """Return the query term coverage of a result.

    Every result must carry one. A result without a valid one is malformed
    output, so it can never be mistaken for usable evidence.
    """
    value = record.get(SEARCH_RESULT_COVERAGE_KEY)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise _malformed("search result has no numeric query_term_coverage.")

    coverage = float(value)
    if not math.isfinite(coverage) or not 0.0 <= coverage <= 1.0:
        raise _malformed("search result query_term_coverage is not between 0 and 1.")
    return coverage


def _coerce_optional_datetime(value: Any) -> datetime | None:
    """Coerce an optional ISO-8601 timestamp into a datetime."""
    if value is None:
        return None

    if isinstance(value, datetime):
        return value

    if isinstance(value, str) and value.strip():
        return datetime.fromisoformat(value)

    return None


def _build_retrieved_document(record: dict[str, Any]) -> RetrievedDocument:
    document_id = record.get("document_id")
    text = record.get("text")
    metadata = record.get("metadata")

    if not isinstance(document_id, str) or not document_id.strip():
        raise _malformed("search result missing document_id.")

    if not isinstance(text, str) or not text.strip():
        raise _malformed(f"search result missing text: {document_id}.")

    if not isinstance(metadata, dict):
        raise _malformed(f"search result missing metadata object: {document_id}.")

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
        query_term_coverage=_coerce_coverage(record),
    )


def record_to_retrieved_document(record: dict[str, Any]) -> RetrievedDocument:
    """Convert one local search record to the public API evidence schema.

    A record that cannot be converted is a search failure, never an unhandled error.
    """
    try:
        return _build_retrieved_document(record)
    except DocumentSearchServiceError:
        raise
    except (ValueError, TypeError) as exc:
        raise _malformed(
            f"search result could not be converted: {type(exc).__name__}."
        ) from exc


def _failed_command_error(result: SearchCommandResult) -> DocumentSearchServiceError:
    reason = _REASON_BY_EXIT_CODE.get(result.returncode, SearchFailureReason.SEARCH_FAILED)
    stderr = result.stderr.strip() or "(empty)"
    return DocumentSearchServiceError(
        f"exit_code={result.returncode} stderr={stderr}",
        reason=reason,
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
    """Search local vector index and return API response schema.

    The question is searched in the records' words (project5_ai.api.question_resolution);
    the response echoes it as asked.
    """
    resolved = resolve_question(request.query, Path(index_path))
    searched = request.model_copy(update={"query": resolved.query}) if resolved.changed else request
    command = build_search_command(
        request=searched,
        index_path=index_path,
        search_script=search_script,
    )

    started_at = time.perf_counter()
    result = command_runner(command, timeout_seconds)
    latency_ms = (time.perf_counter() - started_at) * 1000

    if result.returncode != 0:
        raise _failed_command_error(result)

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

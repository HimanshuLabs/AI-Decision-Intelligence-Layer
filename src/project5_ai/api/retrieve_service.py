"""No-LLM retrieve service for the retrieval API.

The retrieve service is answer-adjacent but still retrieval-only. It returns
evidence records in the public RetrieveResponse schema and does not generate
natural-language answers or call an LLM.
"""

from __future__ import annotations

from pathlib import Path

from project5_ai.api.dependencies import ApiRequestContext
from project5_ai.api.schemas import RetrieveRequest, RetrieveResponse
from project5_ai.api.search_service import (
    DEFAULT_INDEX_PATH,
    DEFAULT_SEARCH_SCRIPT,
    DEFAULT_SEARCH_TIMEOUT_SECONDS,
    SearchCommandRunner,
    run_search_command,
    search_documents_with_local_index,
)


def apply_min_score_filter(
    *,
    response: RetrieveResponse,
    min_score: float | None,
) -> RetrieveResponse:
    """Apply optional minimum score filtering to retrieved evidence."""
    if min_score is None:
        return response

    filtered_results = [
        result for result in response.results if result.score >= min_score
    ]

    debug_trace = response.debug_trace
    if debug_trace is not None:
        debug_trace.details["min_score"] = min_score
        debug_trace.details["pre_min_score_result_count"] = response.total_results
        debug_trace.details["post_min_score_result_count"] = len(filtered_results)

    return RetrieveResponse(
        status="ok" if filtered_results else "empty",
        query=response.query,
        request_id=response.request_id,
        trace_id=response.trace_id,
        total_results=len(filtered_results),
        results=filtered_results,
        debug_trace=debug_trace,
    )


def retrieve_documents_with_local_index(
    *,
    request: RetrieveRequest,
    context: ApiRequestContext,
    index_path: Path = DEFAULT_INDEX_PATH,
    search_script: Path = DEFAULT_SEARCH_SCRIPT,
    timeout_seconds: float = DEFAULT_SEARCH_TIMEOUT_SECONDS,
    command_runner: SearchCommandRunner = run_search_command,
) -> RetrieveResponse:
    """Retrieve evidence from the local index without answer generation."""
    search_response = search_documents_with_local_index(
        request=request,
        context=context,
        index_path=index_path,
        search_script=search_script,
        timeout_seconds=timeout_seconds,
        command_runner=command_runner,
    )

    retrieve_response = RetrieveResponse.model_validate(
        search_response.model_dump(mode="python")
    )

    return apply_min_score_filter(
        response=retrieve_response,
        min_score=request.min_score,
    )

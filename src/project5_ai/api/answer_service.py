"""Grounded answer service adapter for the retrieval API.

This adapter is the API-facing composition layer:

1. retrieve evidence from the local index,
2. build a grounded prompt from that evidence,
3. call the selected optional LLM provider,
4. return an AnswerResponse with traceable retrieval and generation metadata.

The safe default provider is mock. Ollama is optional and only required when the
request selects llm_provider="ollama" and retrieved evidence exists.
"""

from __future__ import annotations

from pathlib import Path

from project5_ai.api.dependencies import ApiRequestContext
from project5_ai.api.retrieve_service import retrieve_documents_with_local_index
from project5_ai.api.schemas import AnswerRequest, AnswerResponse, RetrieveResponse
from project5_ai.api.search_service import (
    DEFAULT_INDEX_PATH,
    DEFAULT_SEARCH_SCRIPT,
    DEFAULT_SEARCH_TIMEOUT_SECONDS,
    SearchCommandRunner,
    run_search_command,
)
from project5_ai.llm import (
    GroundedAnswerResult,
    GroundedAnswerServiceError,
    LlmProvider,
    MockLlmProvider,
    OllamaProvider,
    generate_grounded_answer,
)

ANSWER_NOT_COMPLETED_MESSAGE = "The answer provider could not complete the request."


class AnswerServiceError(RuntimeError):
    """Raised when the API answer service cannot generate a safe response.

    str() of this error is always the one fixed sentence, so it is safe to send
    to a client. The detail is for the server log only.
    """

    def __init__(self, detail: str = "", *, reason: str = "generation_failed") -> None:
        self.reason = reason
        self.detail = detail
        super().__init__(ANSWER_NOT_COMPLETED_MESSAGE)

    @property
    def public_message(self) -> str:
        """Return the fixed sentence a client may see."""
        return ANSWER_NOT_COMPLETED_MESSAGE


def build_answer_provider(provider_name: str) -> LlmProvider:
    """Build an LLM provider from the API provider selector."""
    if provider_name == "mock":
        return MockLlmProvider()

    if provider_name == "ollama":
        return OllamaProvider()

    raise AnswerServiceError(
        f"Unsupported LLM provider: {provider_name}",
        reason="unsupported_provider",
    )


def build_answer_response(
    *,
    request: AnswerRequest,
    retrieval_response: RetrieveResponse,
    answer_result: GroundedAnswerResult,
) -> AnswerResponse:
    """Convert retrieval and generation outputs into the public API schema."""
    returned_results = retrieval_response.results if request.include_evidence else []

    return AnswerResponse(
        status=retrieval_response.status,
        query=retrieval_response.query,
        request_id=retrieval_response.request_id,
        trace_id=retrieval_response.trace_id,
        total_results=retrieval_response.total_results,
        results=returned_results,
        debug_trace=retrieval_response.debug_trace,
        answer_status=answer_result.status.value,
        answer=answer_result.answer,
        evidence_count=answer_result.evidence_count,
        citations=list(answer_result.citations),
        available_citations=list(answer_result.available_citations),
        provider_name=answer_result.provider_name,
        model_name=answer_result.model_name,
        model_version=answer_result.model_version,
        prompt_version=answer_result.prompt_version,
        finish_reason=answer_result.finish_reason,
        usage=dict(answer_result.usage),
        generation_latency_ms=answer_result.generation_latency_ms,
        answer_metadata=dict(answer_result.metadata),
    )


def answer_from_retrieval_response(
    *,
    request: AnswerRequest,
    retrieval_response: RetrieveResponse,
    provider: LlmProvider | None = None,
) -> AnswerResponse:
    """Generate an answer from an already-built retrieval response."""
    active_provider = provider or build_answer_provider(request.llm_provider)

    try:
        answer_result = generate_grounded_answer(
            retrieval_response=retrieval_response,
            provider=active_provider,
        )
    except GroundedAnswerServiceError as exc:
        raise AnswerServiceError(str(exc), reason=exc.reason) from exc

    return build_answer_response(
        request=request,
        retrieval_response=retrieval_response,
        answer_result=answer_result,
    )


def answer_with_local_index(
    *,
    request: AnswerRequest,
    context: ApiRequestContext,
    index_path: Path = DEFAULT_INDEX_PATH,
    search_script: Path = DEFAULT_SEARCH_SCRIPT,
    timeout_seconds: float = DEFAULT_SEARCH_TIMEOUT_SECONDS,
    command_runner: SearchCommandRunner = run_search_command,
    provider: LlmProvider | None = None,
) -> AnswerResponse:
    """Retrieve local evidence first, then generate a grounded answer."""
    retrieval_response = retrieve_documents_with_local_index(
        request=request,
        context=context,
        index_path=index_path,
        search_script=search_script,
        timeout_seconds=timeout_seconds,
        command_runner=command_runner,
    )

    return answer_from_retrieval_response(
        request=request,
        retrieval_response=retrieval_response,
        provider=provider,
    )

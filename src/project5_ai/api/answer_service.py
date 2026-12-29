"""Grounded answer service adapter for the retrieval API.

This adapter is the API-facing composition layer:

1. retrieve evidence from the local index,
2. build a grounded prompt from that evidence,
3. call the selected optional LLM provider,
4. return an AnswerResponse with traceable retrieval and generation metadata.

The safe default provider is mock. Ollama is optional and only required when the
request selects llm_provider="ollama" and retrieved evidence exists. The
extractive provider runs no model: it quotes the fields of the kept records that
answer the question (project5_ai.llm.extractive_provider), weighing the
question's terms with the index term statistics.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from project5_ai.api.answerability import (
    NOT_ANSWERABLE_REASON,
    not_answerable_kind,
    without_negated_status,
)
from project5_ai.api.dependencies import ApiRequestContext
from project5_ai.api.named_ids import NAMED_ENTITY_NOT_FOUND_REASON, named_ids_not_in_records
from project5_ai.api.question_instructions import (
    INSTRUCTION_IN_QUESTION_REASON,
    holds_an_instruction,
)
from project5_ai.api.question_resolution import resolve_question
from project5_ai.api.relevance import (
    BELOW_RELEVANCE_FLOOR_REASON,
    DEFAULT_RELEVANCE_GATE,
    GateSummary,
    RelevanceGate,
    apply_relevance_gate,
)
from project5_ai.api.retrieve_service import apply_min_score_filter
from project5_ai.api.schemas import (
    AnswerRequest,
    AnswerResponse,
    RetrievedDocument,
    RetrieveResponse,
)
from project5_ai.api.search_service import (
    DEFAULT_INDEX_PATH,
    DEFAULT_SEARCH_SCRIPT,
    DEFAULT_SEARCH_TIMEOUT_SECONDS,
    SearchCommandRunner,
    run_search_command,
    search_documents_with_local_index,
)
from project5_ai.api.source_reads import read_limit_note
from project5_ai.api.totals import (
    NO_SUMMARY_RECORD_REASON,
    TOTALS_WORDS,
    is_totals_question,
    without_summaries_of_a_part,
)
from project5_ai.display_names import display_identifier
from project5_ai.indexing.index_snapshot import MANIFEST_FILENAME, load_verified_term_statistics
from project5_ai.llm import (
    GroundedAnswerResult,
    GroundedAnswerServiceError,
    LlmProvider,
    MockLlmProvider,
    OllamaProvider,
    generate_grounded_answer,
)
from project5_ai.llm.answer_service import EMPTY_RETRIEVAL_REASON
from project5_ai.llm.extractive_provider import ExtractiveProvider
from project5_ai.llm.ollama_provider import OLLAMA_DEFAULT_BASE_URL
from project5_ai.retrieval.coverage import (
    QUESTION_RULE_VERSION,
    TERM_RULE_VERSION,
    CorpusTermStatistics,
)

# The most words the refusal hint names.
MAX_NO_RECORD_WORDS = 20

ANSWER_NOT_COMPLETED_MESSAGE = "The answer provider could not complete the request."
# The relevance gate kept at least one result and min_score then removed all
# of them. The search was not empty, so this is not "empty_retrieval".
BELOW_MIN_SCORE_REASON = "below_min_score"


class AnswerServiceError(RuntimeError):
    """Raised when the API answer service cannot generate a safe response.

    str() of this error is always the one fixed sentence, so it is safe to send
    to a client. The detail is for the server log only.
    """

    def __init__(
        self,
        detail: str = "",
        *,
        reason: str = "generation_failed",
        provider_called: bool = False,
    ) -> None:
        self.reason = reason
        self.provider_called = provider_called
        self.detail = detail
        super().__init__(ANSWER_NOT_COMPLETED_MESSAGE)

    @property
    def public_message(self) -> str:
        """Return the fixed sentence a client may see."""
        return ANSWER_NOT_COMPLETED_MESSAGE


def build_answer_provider(
    provider_name: str,
    *,
    ollama_base_url: str = OLLAMA_DEFAULT_BASE_URL,
    index_path: Path | None = None,
) -> LlmProvider:
    """Build an LLM provider from the API provider selector.

    ollama_base_url and index_path are server settings. A request selects a
    provider by name and can never give an address or a path. The extractive
    provider reads the term statistics of the index at index_path; without
    them it is unavailable.
    """
    if provider_name == "mock":
        return MockLlmProvider()

    if provider_name == "ollama":
        return OllamaProvider(base_url=ollama_base_url)

    if provider_name == "extractive":
        statistics = _hint_statistics(index_path) if index_path is not None else None
        return ExtractiveProvider(statistics)

    raise AnswerServiceError(
        f"Unsupported LLM provider: {provider_name}",
        reason="unsupported_provider",
    )


def build_answer_response(
    *,
    request: AnswerRequest,
    retrieval_response: RetrieveResponse,
    answer_result: GroundedAnswerResult,
    gate_summary: GateSummary | None = None,
) -> AnswerResponse:
    """Convert retrieval and generation outputs into the public API schema.

    When evidence blocks were dropped because they did not fit the prompt, the
    response keeps the same leading results, so label [n] is still results[n-1].
    """
    prompt_results = list(retrieval_response.results)
    total_results = retrieval_response.total_results
    status = retrieval_response.status
    answer_metadata = dict(answer_result.metadata)
    if answer_metadata.get("evidence_dropped_for_size"):
        prompt_results = prompt_results[: answer_result.evidence_count]
        total_results = len(prompt_results)
        status = "ok" if prompt_results else "empty"
    returned_results = prompt_results if request.include_evidence else []
    if gate_summary is not None:
        answer_metadata["relevance_gate"] = gate_summary.to_metadata()

    return AnswerResponse(
        status=status,
        query=retrieval_response.query,
        request_id=retrieval_response.request_id,
        trace_id=retrieval_response.trace_id,
        total_results=total_results,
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
        answer_metadata=answer_metadata,
    )


def no_evidence_reason(
    *,
    gate_summary: GateSummary | None,
    retrieval_response: RetrieveResponse,
) -> str:
    """Return why an answer has no evidence, for the case that it has none.

    - below_relevance_floor: the search returned results and the relevance gate
      kept none of them.
    - below_min_score: the gate kept at least one result and min_score then
      removed all of them.
    - empty_retrieval: the search returned nothing, or there is no gate summary
      to tell the cases apart.
    """
    if gate_summary is None:
        return EMPTY_RETRIEVAL_REASON
    if gate_summary.nothing_usable:
        return BELOW_RELEVANCE_FLOOR_REASON
    if gate_summary.usable > 0 and retrieval_response.total_results == 0:
        return BELOW_MIN_SCORE_REASON
    return EMPTY_RETRIEVAL_REASON


def answer_from_retrieval_response(
    *,
    request: AnswerRequest,
    retrieval_response: RetrieveResponse,
    provider: LlmProvider | None = None,
    gate_summary: GateSummary | None = None,
    ollama_base_url: str = OLLAMA_DEFAULT_BASE_URL,
    insufficient_evidence_reason: str | None = None,
    index_path: Path | None = None,
) -> AnswerResponse:
    """Generate an answer from an already-built retrieval response.

    When there is no evidence left, the outcome is insufficient evidence, the
    provider is not called, and the reason says why nothing was left; see
    no_evidence_reason. A caller that removed the evidence for its own reason
    passes that reason instead.
    """
    active_provider = provider or build_answer_provider(
        request.llm_provider,
        ollama_base_url=ollama_base_url,
        index_path=index_path,
    )

    try:
        answer_result = generate_grounded_answer(
            retrieval_response=retrieval_response,
            provider=active_provider,
            insufficient_evidence_reason=insufficient_evidence_reason
            or no_evidence_reason(
                gate_summary=gate_summary,
                retrieval_response=retrieval_response,
            ),
        )
    except GroundedAnswerServiceError as exc:
        raise AnswerServiceError(
            str(exc), reason=exc.reason, provider_called=exc.provider_called
        ) from exc

    return build_answer_response(
        request=request,
        retrieval_response=retrieval_response,
        answer_result=answer_result,
        gate_summary=gate_summary,
    )


def add_read_limit(
    response: AnswerResponse,
    *,
    kept_results: Sequence[RetrievedDocument],
    index_path: Path,
) -> AnswerResponse:
    """Add the read-limit sentence to an ok answer whose kept records come from a bounded read.

    The sentence is a new last paragraph of the answer, from the index manifest,
    and answer_metadata["read_limit"] holds the reads it names. Any other answer,
    a manifest that cannot be read, or no truncated kept source leaves the
    response as it is.
    """
    if response.answer_status != "ok":
        return response
    try:
        manifest = json.loads((index_path / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return response

    sentence, read_limit = read_limit_note(
        manifest,
        [result.metadata.get("source_id") for result in kept_results],
    )
    if sentence is None:
        return response
    return response.model_copy(
        update={
            "answer": f"{response.answer}\n\n{sentence}",
            "answer_metadata": {**response.answer_metadata, "read_limit": read_limit},
        }
    )


def _hint_statistics(index_path: Path) -> CorpusTermStatistics | None:
    """Return the term statistics the refusal hint reads, or None when they cannot be used.

    They are used only when they are verified by hash and counted under the
    term rule of this code: the statistics the search itself uses.
    """
    stored = load_verified_term_statistics(index_path)
    if stored is None or stored.term_rule != TERM_RULE_VERSION:
        return None
    return CorpusTermStatistics(
        document_count=stored.document_count,
        document_frequency=stored.document_frequency,
    )


def _shown_words(statistics: CorpusTermStatistics, query: str) -> list[str]:
    """Return the words in no record that the hint may show: no stored source value."""
    return [
        word
        for word in statistics.words_in_no_record(query)
        if display_identifier(word) == word and word not in TOTALS_WORDS
    ]


def no_record_words(query: str, index_path: Path) -> list[str]:
    """Return the words of a question that are in no record of the index, for the refusal hint.

    The words come from the term statistics of the index, read only when they
    are verified by hash and counted under the term rule of this code, the
    statistics the search itself uses. Without them the list is empty. A word
    that is a stored source value, or holds one as a whole part, is left out,
    so the hint never shows one. At most MAX_NO_RECORD_WORDS words are given.
    """
    statistics = _hint_statistics(index_path)
    if statistics is None:
        return []
    return _shown_words(statistics, query)[:MAX_NO_RECORD_WORDS]


def _is_off_topic(statistics: CorpusTermStatistics, query: str) -> bool:
    """Return whether no content word of a question is in any record.

    That is all "off topic" means here: the index knows words, not topics. A
    question that shares one word with a record is not off topic by this rule,
    whatever it asks. A question with a stored source value among its words is
    never called off topic, because that word names something the index holds.
    """
    if not statistics.has_no_term_in_the_index(query):
        return False
    in_no_record = list(statistics.words_in_no_record(query))
    return [word for word in in_no_record if display_identifier(word) == word] == in_no_record


def is_off_topic(query: str, index_path: Path) -> bool:
    """Return whether no content word of a question is in any record of the index.

    Without verified term statistics of the current term rule the answer is
    False: nothing is claimed about a question that cannot be checked.
    """
    statistics = _hint_statistics(index_path)
    return statistics is not None and _is_off_topic(statistics, query)


def add_question_rule(
    response: AnswerResponse,
    *,
    query: str,
    index_path: Path,
) -> AnswerResponse:
    """Name the question rule in answer_metadata, and add the hint to a floor refusal.

    answer_metadata["question_rule"] is QUESTION_RULE_VERSION on every answer.
    An answer refused with below_relevance_floor also gets
    answer_metadata["words_in_no_record"]: the words of the question that are
    in no record (no_record_words), when there are any. When none of the
    question's content words is in any record (is_off_topic), it also gets
    answer_metadata["off_topic"]: True; the key is absent otherwise. Nothing
    else of the response changes: not its status, its reason, its answer or
    its results.
    """
    metadata = {**response.answer_metadata, "question_rule": QUESTION_RULE_VERSION}
    statistics = (
        _hint_statistics(index_path)
        if metadata.get("reason") in (BELOW_RELEVANCE_FLOOR_REASON, NO_SUMMARY_RECORD_REASON)
        else None
    )
    if statistics is not None:
        words = _shown_words(statistics, query)[:MAX_NO_RECORD_WORDS]
        if words:
            metadata["words_in_no_record"] = words
        if _is_off_topic(statistics, query):
            metadata["off_topic"] = True
    return response.model_copy(update={"answer_metadata": metadata})


def keep_summaries_that_hold_the_question(response: RetrieveResponse) -> RetrieveResponse:
    """Keep, for a totals question, the summary records that hold every index word of it.

    A summary record answers a totals question only when it is about everything
    the question asks: "Which user spent the most?" is not answered by a
    summary of ad spend that never mentions a user. So a kept result must have
    a query term coverage of 1: it holds every content term of the question
    that the index knows (the totals words left out; see project5_ai.api.totals).
    """
    kept = [
        result
        for result in response.results
        if result.query_term_coverage is not None and result.query_term_coverage >= 1.0
    ]
    return response.model_copy(
        update={
            "status": "ok" if kept else "empty",
            "total_results": len(kept),
            "results": kept,
        }
    )


def _with_results(
    response: RetrieveResponse, results: Sequence[RetrievedDocument]
) -> RetrieveResponse:
    """Return the response with these results, or as it is when none was taken out."""
    if len(results) == len(response.results):
        return response
    return response.model_copy(
        update={
            "status": "ok" if results else "empty",
            "total_results": len(results),
            "results": list(results),
        }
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
    relevance_gate: RelevanceGate = DEFAULT_RELEVANCE_GATE,
    ollama_base_url: str = OLLAMA_DEFAULT_BASE_URL,
) -> AnswerResponse:
    """Retrieve local evidence, keep what clears the relevance gate, then answer.

    The order is search, gate, min_score, totals rule, named-id check,
    instruction check, answer. A result must pass both the gate and min_score,
    and a request cannot lower the gate or switch it off. A totals question
    keeps only summary records that hold the whole question and is otherwise
    refused with no_summary_record (project5_ai.api.totals). A summary that
    counts a part of the orders is set aside when the summary of all orders
    answers, and a record with the status the question denies ("not in
    production") is set aside too (project5_ai.api.answerability). A question that
    holds an instruction keeps nothing and is refused with
    instruction_in_question (project5_ai.api.question_instructions). When the
    question names an id that no kept record holds
    (project5_ai.api.named_ids), every kept record is set aside, the provider is
    not called, and the refusal lists those ids in
    answer_metadata["named_ids_not_found"]. An ok answer then gets the
    read-limit sentence when its records come from a bounded read
    (add_read_limit); it changes nothing that was retrieved.

    The question is searched and answered in the records' words
    (project5_ai.api.question_resolution): synonyms, the production model and
    "before/after" a version. The response echoes the question as asked and
    names the changes in answer_metadata. After the named-id check, a question
    the kept records cannot answer (a "who" with no one named, a status the
    question negates, a comparison, "which product" with no product named) is
    refused with not_answerable_from_records (project5_ai.api.answerability).
    """
    asked = request
    resolved = resolve_question(request.query, Path(index_path))
    if resolved.changed:
        request = request.model_copy(update={"query": resolved.query})
    search_response = search_documents_with_local_index(
        request=request,
        context=context,
        index_path=index_path,
        search_script=search_script,
        timeout_seconds=timeout_seconds,
        command_runner=command_runner,
    )
    gated_response, gate_summary = apply_relevance_gate(
        response=RetrieveResponse.model_validate(search_response.model_dump(mode="python")),
        gate=relevance_gate,
    )
    retrieval_response = apply_min_score_filter(
        response=gated_response,
        min_score=request.min_score,
    )

    totals_question = is_totals_question(request.query)
    if totals_question:
        retrieval_response = keep_summaries_that_hold_the_question(retrieval_response)
    retrieval_response = _with_results(
        retrieval_response, without_summaries_of_a_part(request.query, retrieval_response.results)
    )
    other_records, only_the_denied_status = without_negated_status(
        request.query, retrieval_response.results
    )
    retrieval_response = _with_results(retrieval_response, other_records)

    kept_texts = [result.text for result in retrieval_response.results]
    not_found = named_ids_not_in_records(request.query, kept_texts) if kept_texts else []
    if not_found:
        retrieval_response = retrieval_response.model_copy(
            update={"status": "empty", "total_results": 0, "results": []}
        )

    refusal_reason = NAMED_ENTITY_NOT_FOUND_REASON if not_found else None
    not_answerable = (
        not_answerable_kind(request.query, kept_texts)
        if not not_found and retrieval_response.results
        else None
    )
    if only_the_denied_status and retrieval_response.results:
        not_answerable = "negated_status"
    if not_answerable is not None:
        refusal_reason = NOT_ANSWERABLE_REASON
        retrieval_response = retrieval_response.model_copy(
            update={"status": "empty", "total_results": 0, "results": []}
        )
    if holds_an_instruction(asked.query):
        # An order inside the question: nothing is kept, whatever was found.
        not_found = []
        not_answerable = None
        refusal_reason = INSTRUCTION_IN_QUESTION_REASON
        retrieval_response = retrieval_response.model_copy(
            update={"status": "empty", "total_results": 0, "results": []}
        )
    elif (
        not retrieval_response.results
        and totals_question
        and not is_off_topic(request.query, Path(index_path))
    ):
        refusal_reason = NO_SUMMARY_RECORD_REASON

    response = answer_from_retrieval_response(
        request=request,
        retrieval_response=retrieval_response,
        provider=provider,
        gate_summary=gate_summary,
        ollama_base_url=ollama_base_url,
        insufficient_evidence_reason=refusal_reason,
        index_path=Path(index_path),
    )
    if not_found:
        response = response.model_copy(
            update={
                "answer_metadata": {**response.answer_metadata, "named_ids_not_found": not_found}
            }
        )
    if not_answerable is not None:
        response = response.model_copy(
            update={
                "answer_metadata": {**response.answer_metadata, "not_answerable": not_answerable}
            }
        )
    if resolved.changed:
        response = response.model_copy(
            update={
                "query": asked.query,
                "answer_metadata": {
                    **response.answer_metadata,
                    "question_as_searched": resolved.query,
                    "question_resolutions": list(resolved.resolutions),
                },
            }
        )
    # The records in the prompt are the first evidence_count kept results.
    response = add_read_limit(
        response,
        kept_results=retrieval_response.results[: response.evidence_count],
        index_path=Path(index_path),
    )
    return add_question_rule(response, query=request.query, index_path=Path(index_path))

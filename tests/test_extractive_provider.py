"""Tests for the extractive answer provider: the answer quotes the record fields that answer.

The record texts below have the form of the generated documents. The provider is
checked on its own, through the provider builder, through the grounded answer
service (the grounding validator reads its answers like any other), and on the
real index built from the committed sample.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from project5_ai.api.answer_service import answer_with_local_index, build_answer_provider
from project5_ai.api.dependencies import ApiRequestContext
from project5_ai.api.schemas import AnswerRequest
from project5_ai.llm import (
    LlmGenerationRequest,
    LlmMessage,
    LlmProviderUnavailableError,
    validate_generated_answer,
)
from project5_ai.llm.extractive_provider import (
    EXTRACTIVE_PROVIDER_NAME,
    ExtractiveProvider,
    extractive_answer,
)
from project5_ai.llm.prompts import RetrievedEvidenceForPrompt
from project5_ai.retrieval.coverage import CorpusTermStatistics

REPO_ROOT = Path(__file__).resolve().parents[1]
CONSOLE_HTML = REPO_ROOT / "src" / "project5_ai" / "api" / "static" / "console.html"

MODEL_V003 = (
    "ML-Pipeline-Anomaly-Detection model registry record isolation_forest:v003 from "
    "model_metadata. Domain tag: ml_model_registry. Event timestamp: "
    "2026-06-10T04:03:12+00:00. Model isolation_forest version v003. Algorithm: "
    "IsolationForest. Status: retired. Active: false. Approved for production: false. "
    "Feature schema version: feature_schema_v002. Archived at: 2026-07-01."
)
MODEL_V008 = (
    "ML-Pipeline-Anomaly-Detection model registry record isolation_forest:v008 from "
    "model_metadata. Domain tag: ml_model_registry. Event timestamp: "
    "2026-11-29T04:03:12+00:00. Model isolation_forest version v008. Algorithm: "
    "IsolationForest. Status: production. Active: true. Approved for production: true. "
    "Feature schema version: feature_schema_v003."
)
USER_FEATURES = (
    "Real-time-personalization-pipeline user feature record 11 from user_features. "
    "Domain tag: feature_store. User id: 11. Total events: 37. Purchase count: 1. "
    "Search count: 5."
)
CAMPAIGN_10 = (
    "Batch-Lakehouse-Marketing-Analytics campaign performance record 10 from "
    "mart_campaign_performance. Domain tag: marketing_campaigns. Campaign id: 10. Campaign name: "
    "Google Search New Arrivals 10. Channel: google. ROAS the ad platform reports: 2.0501. "
    "Return on ad spend (ROAS): 4.3968."
)
CUSTOMER_TOTALS = (
    "Batch-Lakehouse-Marketing-Analytics KPI summary customer_totals: all customers. "
    "Domain tag: marketing_kpi_summary. Customers: 400000. "
    "Average lifetime value of a customer: INR 7857.33. "
    "Average lifetime value of a customer with at least one order: INR 8270.11."
)
REVENUE_TOTALS = (
    "Batch-Lakehouse-Marketing-Analytics KPI summary revenue_totals: revenue and orders of the "
    "whole period. Domain tag: marketing_kpi_summary. Orders: 1147842. "
    "Average order value: INR 2738.11."
)
RANKING = (
    "Batch-Lakehouse-Marketing-Analytics KPI summary product_ranking: products by revenue. "
    "Domain tag: marketing_kpi_summary. In order of product revenue, top first. "
    "Rank 1: Velvora Shampoo, INR 4498584.51. Rank 2: Lumio Lamp, INR 3001.00."
)


def evidence(*texts: str, entities: tuple[str, ...] = ()) -> list[RetrievedEvidenceForPrompt]:
    """Return evidence records labelled [1], [2], ... in order."""
    return [
        RetrievedEvidenceForPrompt(
            document_id=f"doc_{index}",
            text=text,
            citation=f"[{index}]",
            metadata={"source_entity": entities[index - 1]} if entities else {},
        )
        for index, text in enumerate([*texts], start=1)
    ]


def statistics(*texts: str) -> CorpusTermStatistics:
    return CorpusTermStatistics.from_texts(texts)


def generation_request() -> LlmGenerationRequest:
    return LlmGenerationRequest(
        request_id="req_extractive",
        prompt_version="v1",
        messages=(LlmMessage(role="user", content="question"),),
    )


def test_answer_quotes_the_field_the_question_asks_for() -> None:
    records = evidence(MODEL_V003, entities=("model_metadata",))
    answer = extractive_answer(
        "Which feature schema does v003 use?", records, statistics(MODEL_V003, MODEL_V008)
    )

    assert answer == (
        "Model isolation_forest version v003. Status: retired. "
        "Feature schema version: feature_schema_v002. [1]"
    )


def test_false_status_field_is_written_as_not() -> None:
    records = evidence(MODEL_V003, entities=("model_metadata",))
    answer = extractive_answer(
        "Is v003 approved for production?", records, statistics(MODEL_V003, MODEL_V008)
    )

    assert answer is not None
    assert "Not approved for production" in answer
    assert "Approved for production: false" not in answer
    assert validate_generated_answer(answer=answer, evidence=records).is_supported


def test_named_id_is_answered_from_the_record_that_holds_it() -> None:
    records = evidence(MODEL_V008, MODEL_V003, entities=("model_metadata",) * 2)
    answer = extractive_answer(
        "What is the status of v003?", records, statistics(MODEL_V003, MODEL_V008)
    )

    assert answer == "Model isolation_forest version v003. Status: retired. [2]"


def test_record_without_a_key_field_lists_its_fields() -> None:
    records = evidence(USER_FEATURES, entities=("user_features",))
    answer = extractive_answer("Tell me about user 11.", records, statistics(USER_FEATURES))

    assert answer == "User id: 11. Total events: 37. Purchase count: 1. Search count: 5. [1]"


def test_ranking_question_is_answered_from_the_ranking_record() -> None:
    records = evidence(USER_FEATURES, RANKING, entities=("user_features", "marts_kpi_summary"))
    answer = extractive_answer(
        "Which product has the highest revenue?", records, statistics(USER_FEATURES, RANKING)
    )

    assert answer == (
        "In order of product revenue, top first. Rank 1: Velvora Shampoo, INR 4498584.51. [2]"
    )


def test_a_label_that_spells_out_the_question_word_wins_a_tie() -> None:
    records = evidence(CAMPAIGN_10, entities=("mart_campaign_performance",))
    stats = statistics(CAMPAIGN_10, USER_FEATURES)

    assert extractive_answer("What is the ROAS of campaign 10?", records, stats) == (
        "Campaign id: 10. Campaign name: Google Search New Arrivals 10. "
        "Return on ad spend (ROAS): 4.3968. [1]"
    )
    assert extractive_answer(
        "What ROAS does the ad platform report for campaign 10?", records, stats
    ) == (
        "Campaign id: 10. Campaign name: Google Search New Arrivals 10. "
        "ROAS the ad platform reports: 2.0501. [1]"
    )


def test_the_record_whose_label_names_the_question_wins_a_tie() -> None:
    records = evidence(
        CUSTOMER_TOTALS, REVENUE_TOTALS, entities=("marts_kpi_summary", "marts_kpi_summary")
    )
    stats = statistics(CUSTOMER_TOTALS, REVENUE_TOTALS, USER_FEATURES)

    assert extractive_answer("What is the average order value?", records, stats) == (
        "Revenue and orders of the whole period. Average order value: INR 2738.11. [2]"
    )


def test_no_evidence_gives_no_answer() -> None:
    assert extractive_answer("What is the status of v003?", [], statistics(MODEL_V003)) is None


def test_every_answer_line_passes_the_grounding_validator() -> None:
    texts = (MODEL_V003, MODEL_V008, USER_FEATURES, RANKING)
    records = evidence(
        *texts,
        entities=("model_metadata", "model_metadata", "user_features", "marts_kpi_summary"),
    )
    stats = statistics(*texts)
    for question in (
        "Which feature schema does the production model use?",
        "Is v008 active?",
        "How many purchases did user 11 make?",
        "Which product has the highest revenue?",
        "List the models.",
    ):
        answer = extractive_answer(question, records, stats)
        assert answer is not None, question
        result = validate_generated_answer(answer=answer, evidence=records)
        assert result.is_supported, (question, answer, result.unsupported_reasons)


def test_provider_answers_from_evidence_and_names_itself() -> None:
    provider = ExtractiveProvider(statistics(MODEL_V003, MODEL_V008))
    records = evidence(MODEL_V003, entities=("model_metadata",))
    result = provider.generate_from_evidence(
        generation_request(), question="Is v003 approved for production?", evidence=records
    )

    assert provider.provider_name == EXTRACTIVE_PROVIDER_NAME
    assert "Not approved for production" in result.content
    assert result.metadata["extractive"] is True


def test_provider_without_statistics_is_unavailable() -> None:
    provider = ExtractiveProvider(None)

    with pytest.raises(LlmProviderUnavailableError):
        provider.generate_from_evidence(
            generation_request(), question="q", evidence=evidence(MODEL_V003)
        )
    with pytest.raises(LlmProviderUnavailableError):
        provider.generate(generation_request())


def test_builder_returns_the_extractive_provider() -> None:
    provider = build_answer_provider("extractive")

    assert isinstance(provider, ExtractiveProvider)


def test_request_accepts_extractive_and_keeps_mock_as_the_api_default() -> None:
    assert AnswerRequest(query="q", llm_provider="extractive").llm_provider == "extractive"
    assert AnswerRequest(query="q").llm_provider == "mock"
    with pytest.raises(ValidationError):
        AnswerRequest(query="q", llm_provider="openai")


def test_console_selects_the_extractive_answer_by_default() -> None:
    html = CONSOLE_HTML.read_text(encoding="utf-8")

    assert '<option value="extractive" selected>' in html
    assert '<option value="mock" selected>' not in html


def run_script(name: str, *args: str) -> None:
    subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / f"{name}.py"), *args],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )


@pytest.fixture(scope="module")
def real_index(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Build a real index from the committed sample through the stage scripts."""
    root = tmp_path_factory.mktemp("extractive")
    extract = root / "source_extracts.jsonl"
    documents = root / "documents.jsonl"
    validated = root / "documents_validated.jsonl"
    chunks = root / "chunks.jsonl"
    index_dir = root / "vector_index"
    run_script("extract_sources", "--mode", "sample", "--output", str(extract))
    run_script("generate_documents", "--input", str(extract), "--output", str(documents))
    run_script("validate_documents", "--input", str(documents), "--output", str(validated))
    run_script("chunk_documents", "--input", str(validated), "--output", str(chunks))
    run_script(
        "incremental_index",
        "--chunks",
        str(chunks),
        "--index-dir",
        str(index_dir),
        "--state-dir",
        str(root / "state"),
    )
    return index_dir


def test_answer_on_the_real_index_quotes_the_record_and_cites_it(real_index: Path) -> None:
    response = answer_with_local_index(
        request=AnswerRequest(
            query="Which event shows user_001 viewed product sku_001?",
            llm_provider="extractive",
            include_evidence=True,
        ),
        context=ApiRequestContext(request_id="req_extractive", trace_id="trace_extractive"),
        index_path=real_index,
    )

    assert response.answer_status == "ok"
    assert response.provider_name == EXTRACTIVE_PROVIDER_NAME
    assert "User user_001 performed event product_view for product sku_001" in response.answer
    assert "[1]" in response.answer
    assert not response.answer.startswith("Mock grounded answer")

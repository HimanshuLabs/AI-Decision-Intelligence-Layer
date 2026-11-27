"""Tests for the keyword tokenizer and for stopwords in the keyword query."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from project5_ai.retrieval import reranker
from project5_ai.retrieval.keyword import (
    KeywordSearchDocument,
    KeywordSearchRequest,
    LocalKeywordIndex,
    keyword_query_terms,
    tokenize_keyword_text,
)
from project5_ai.retrieval.stopwords import QUERY_STOPWORDS

REPO_ROOT = Path(__file__).resolve().parents[1]
PREDICTION_ID = "00181a39-fb72-4781-a1b9-140ff4509013"
STOPWORDS_TEXT = (
    "a about all also am an and any are as at be been but by can could describe did do "
    "does explain find for from give had has have he her his how i if in into is it its "
    "list me my no not of on or our please she should show so some tell than that the "
    "their them then there these they this those to us was we were what when where which "
    "who whom whose why will with would you your"
)
RECORD_TEXTS = {
    "model_v001": (
        "ML-Pipeline-Anomaly-Detection model registry record isolation_forest:v001 from "
        "model_metadata. "
        "Status: retired. Notes: Promoted as the first active model."
    ),
    "model_v004": (
        "ML-Pipeline-Anomaly-Detection model registry record isolation_forest:v004 from "
        "model_metadata. "
        "Status: production. Notes: One model per entity type."
    ),
    "prediction": (
        f"ML-Pipeline-Anomaly-Detection prediction record {PREDICTION_ID} from prediction_outputs. "
        "Entity type: user. Feature schema version: feature_schema_v003."
    ),
}
THE_AND_OF_TEXTS = {
    "previous": "Retained as the previous model.",
    "segmented": "One model per type of entity.",
}


def build_index(texts: dict[str, str]) -> LocalKeywordIndex:
    return LocalKeywordIndex(
        [
            KeywordSearchDocument(document_id=document_id, text=text)
            for document_id, text in texts.items()
        ]
    )


def search_ids(index: LocalKeywordIndex, query: str) -> list[str]:
    results = index.search(KeywordSearchRequest(query=query, top_k=5))
    return [result.document_id for result in results]


def test_tokenizer_drops_punctuation_before_and_after_a_token() -> None:
    tokens = tokenize_keyword_text("Status: production. Active: true (v004), #tag -dash- end.")

    assert tokens == ("status", "production", "active", "true", "v004", "tag", "dash", "end")


def test_tokenizer_keeps_punctuation_inside_a_token() -> None:
    text = (
        "project1.files.events_sample, model:v002. isolation_forest:v004: "
        f"feature_schema_v003; {PREDICTION_ID}."
    )

    assert tokenize_keyword_text(text) == (
        "project1.files.events_sample",
        "model:v002",
        "isolation_forest:v004",
        "feature_schema_v003",
        PREDICTION_ID,
    )
    assert tokenize_keyword_text("2026-11-16T04:18:54.069261+00:00.") == (
        "2026-11-16t04:18:54.069261",
        "00:00",
    )
    assert tokenize_keyword_text("Subject: v005 -> v004.") == ("subject", "v005", "v004")
    assert tokenize_keyword_text("mean/variance.") == ("mean/variance",)


def test_a_word_at_the_end_of_a_sentence_matches() -> None:
    index = build_index(RECORD_TEXTS)

    results = index.search(KeywordSearchRequest(query="retired", top_k=5))

    assert [result.document_id for result in results] == ["model_v001"]
    assert results[0].matched_terms == ("retired",)
    assert results[0].term_frequencies == {"retired": 1}
    assert search_ids(index, "feature_schema_v003") == ["prediction"]


def test_a_word_followed_by_a_colon_matches() -> None:
    index = build_index(RECORD_TEXTS)

    results = index.search(KeywordSearchRequest(query="notes", top_k=5))

    assert sorted(result.document_id for result in results) == ["model_v001", "model_v004"]
    assert all(result.matched_terms == ("notes",) for result in results)


def test_stopwords_are_removed_from_the_query_only() -> None:
    assert keyword_query_terms("What is the capital of France?") == ("capital", "france")
    assert keyword_query_terms("Which model version is active in production?") == (
        "model",
        "version",
        "active",
        "production",
    )
    assert keyword_query_terms("the model THE model") == ("model",)
    assert tokenize_keyword_text("the capital of") == ("the", "capital", "of")


def test_a_query_made_only_of_stopwords_returns_nothing() -> None:
    index = build_index(THE_AND_OF_TEXTS)

    assert "the" in tokenize_keyword_text(THE_AND_OF_TEXTS["previous"])
    assert "of" in tokenize_keyword_text(THE_AND_OF_TEXTS["segmented"])
    assert keyword_query_terms("What is the of it?") == ()
    assert search_ids(index, "What is the of it?") == []


def test_capital_of_france_gets_no_keyword_result_when_only_the_and_of_match() -> None:
    index = build_index(THE_AND_OF_TEXTS)

    assert search_ids(index, "What is the capital of France?") == []
    assert search_ids(index, "previous model") == ["previous", "segmented"]


def test_pinned_query_stopwords() -> None:
    assert QUERY_STOPWORDS == frozenset(STOPWORDS_TEXT.split())
    assert len(QUERY_STOPWORDS) == 85


def test_reranker_stopwords_are_a_subset_of_the_query_stopwords() -> None:
    assert len(reranker._STOPWORDS) == 20
    assert reranker._STOPWORDS <= QUERY_STOPWORDS


def run_script(name: str, *arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, f"scripts/{name}.py", *arguments],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )


@pytest.fixture(scope="module")
def real_index(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Build a real index from the committed sample through the stage scripts."""
    root = tmp_path_factory.mktemp("keyword_tokenizer")
    extract = root / "source_extracts.jsonl"
    documents = root / "documents.jsonl"
    validated = root / "documents_validated.jsonl"
    chunks = root / "chunks.jsonl"
    index_dir = root / "vector_index"
    steps = [
        ("extract_sources", "--mode", "sample", "--output", str(extract)),
        ("generate_documents", "--input", str(extract), "--output", str(documents)),
        ("validate_documents", "--input", str(documents), "--output", str(validated)),
        ("chunk_documents", "--input", str(validated), "--output", str(chunks)),
        (
            "incremental_index",
            "--chunks",
            str(chunks),
            "--index-dir",
            str(index_dir),
            "--state-dir",
            str(root / "state"),
        ),
    ]
    for name, *arguments in steps:
        result = run_script(name, *arguments)
        assert result.returncode == 0, (name, result.stderr)
    return index_dir


def search(index_dir: Path, mode: str, query: str) -> dict[str, Any]:
    """Run the real search script and return its one JSON document."""
    result = run_script(
        "search_vector_index",
        "--json",
        f"--index-dir={index_dir}",
        f"--mode={mode}",
        f"--query={query}",
    )
    assert result.returncode == 0, result.stderr
    document = json.loads(result.stdout)
    assert document["schema_version"] == "search_results.v2"
    return document


def test_search_script_matches_words_next_to_punctuation(real_index: Path) -> None:
    sentence_end = search(real_index, "keyword", "sku_009")
    before_colon = search(real_index, "keyword", "tag")

    assert [item["metadata"]["source_record_id"] for item in sentence_end["results"]] == [
        "evt_sample_002"
    ]
    assert sentence_end["results"][0]["matched_terms"] == ["sku_009"]
    assert sentence_end["results"][0]["term_frequencies"] == {"sku_009": 1}
    assert before_colon["result_count"] == 2
    assert all(item["matched_terms"] == ["tag"] for item in before_colon["results"])


def test_search_script_drops_stopwords_from_the_keyword_query(real_index: Path) -> None:
    off_topic = search(real_index, "keyword", "What is the capital of France?")
    only_stopwords = search(real_index, "keyword", "for from the")
    mixed = search(real_index, "keyword", "for from sku_001")
    hybrid = search(real_index, "hybrid", "for from the")

    assert off_topic["results"] == []
    assert only_stopwords["result_count"] == 0
    assert [item["matched_terms"] for item in mixed["results"]] == [["sku_001"]]
    assert hybrid["result_count"] == 2
    assert all(item["matched_channels"] == ["vector"] for item in hybrid["results"])


def single_result(index: LocalKeywordIndex, query: str):
    results = index.search(KeywordSearchRequest(query=query, top_k=5))
    assert len(results) == 1
    return results[0]


def test_a_plural_query_word_matches_a_singular_document_word() -> None:
    index = build_index(
        {"product": "Entity type: product.", "customer": "Entity type: customer."}
    )

    result = single_result(index, "products")

    assert result.document_id == "product"
    assert result.matched_terms == ("products",)
    assert result.term_frequencies == {"products": 1}


def test_a_singular_query_word_matches_a_plural_document_word() -> None:
    index = build_index(
        {"user": "Unique products interacted: 2.", "other": "Unique events: 3."}
    )

    result = single_result(index, "product")

    assert result.document_id == "user"
    assert result.matched_terms == ("product",)
    assert result.term_frequencies == {"product": 1}


def test_anomalies_matches_anomaly() -> None:
    index = build_index({"prediction": "Anomaly score: 0.1.", "drift": "Drift status: normal."})

    result = single_result(index, "anomalies")

    assert result.document_id == "prediction"
    assert result.matched_terms == ("anomalies",)


@pytest.mark.parametrize(
    ("word", "without_s"),
    [
        ("status", "statu"),
        ("class", "clas"),
        ("bonus", "bonu"),
        ("analysis", "analysi"),
        ("roas", "roa"),
        ("ids", "id"),
        ("v004s", "v004"),
        ("sku_009s", "sku_009"),
        ("isolation_forest:v004s", "isolation_forest:v004"),
    ],
)
def test_words_that_fold_plural_keeps_are_not_folded(word: str, without_s: str) -> None:
    index = build_index({"exact": f"Value: {word}.", "shorter": f"Value: {without_s}."})

    assert search_ids(index, word) == ["exact"]
    assert search_ids(index, without_s) == ["shorter"]


@pytest.mark.parametrize("token", ["v004", "isolation_forest:v004", "sku_009", "status", "roas"])
def test_identifiers_and_kept_endings_still_match_themselves(token: str) -> None:
    index = build_index({"holder": f"Record {token} here.", "other": "Record elsewhere."})

    result = single_result(index, token)

    assert result.document_id == "holder"
    assert result.matched_terms == (token,)
    assert result.term_frequencies == {token: 1}


def test_two_query_words_with_one_folded_form_count_once() -> None:
    index = build_index({"product": "One product here.", "other": "Other text here."})

    both = single_result(index, "products product")
    plural_only = single_result(index, "products")

    assert both.matched_terms == ("products",)
    assert both.term_frequencies == {"products": 1}
    assert both.score == plural_only.score


def test_folding_does_not_change_document_lengths() -> None:
    texts = {
        "plurals": "products product anomalies anomaly",
        "kept": "status statuses roas v004s",
        "plain": "one two",
    }
    index = build_index(texts)

    token_counts = [len(tokenize_keyword_text(text)) for text in texts.values()]
    assert token_counts == [4, 4, 2]
    assert index.average_document_length == sum(token_counts) / len(token_counts)

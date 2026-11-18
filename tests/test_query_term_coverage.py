"""Tests for query term coverage, the signal the relevance gate reads."""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from project5_ai.retrieval.coverage import (
    TERM_RULE_VERSION,
    CorpusTermStatistics,
    content_terms,
    fold_plural,
    text_terms,
)
from project5_ai.retrieval.keyword import tokenize_keyword_text
from project5_ai.retrieval.search_protocol import (
    SEARCH_OUTPUT_SCHEMA_VERSION,
    SEARCH_RESULT_COVERAGE_KEY,
)
from project5_ai.retrieval.stopwords import QUERY_STOPWORDS

REPO_ROOT = Path(__file__).resolve().parents[1]
RECORD_UUID = "8fef5c72-cebb-46f7-bd5b-3905df4dde22"
CORPUS = (
    "Model record isolation_forest:v004. Status: active. Predictions use this model.",
    "Model record isolation_forest:v003. Status: archived. Class: anomaly model.",
    "Prediction record for campaign 4548. Status: scored. Model isolation_forest:v004.",
    "Drift event for gross_revenue. Status: detected. Model isolation_forest:v004.",
)
# Word and what it folds to. The last line shows what the guards cost: a plural
# of a word ending in "a" is kept, because "roas" must be kept.
FOLDED = {
    "predictions": "prediction",
    "anomalies": "anomaly",
    "users": "user",
    "ties": "tie",
    "status": "status",
    "roas": "roas",
    "class": "class",
    "analysis": "analysis",
    "gas": "gas",
    "model": "model",
    "v004": "v004",
    "feature_schema_v003": "feature_schema_v003",
    "8fef5c72": "8fef5c72",
    "cebb": "cebb",
    "schemas": "schemas",
}


def run_search(*arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "scripts/search_vector_index.py", *arguments],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )


def run_stage(name: str, *arguments: str) -> None:
    result = subprocess.run(
        [sys.executable, f"scripts/{name}.py", *arguments],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, (name, result.stderr)


@pytest.fixture(scope="module")
def real_index(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Build a real index from the committed sample through the stage scripts."""
    root = tmp_path_factory.mktemp("query_term_coverage")
    extract = root / "source_extracts.jsonl"
    documents = root / "documents.jsonl"
    validated = root / "documents_validated.jsonl"
    chunks = root / "chunks.jsonl"
    index_dir = root / "vector_index"
    run_stage("extract_sources", "--mode", "sample", "--output", str(extract))
    run_stage("generate_documents", "--input", str(extract), "--output", str(documents))
    run_stage("validate_documents", "--input", str(documents), "--output", str(validated))
    run_stage("chunk_documents", "--input", str(validated), "--output", str(chunks))
    run_stage(
        "incremental_index",
        "--chunks",
        str(chunks),
        "--index-dir",
        str(index_dir),
        "--state-dir",
        str(root / "state"),
    )
    return index_dir


def index_statistics(index_dir: Path) -> CorpusTermStatistics:
    lines = (index_dir / "documents.jsonl").read_text(encoding="utf-8").splitlines()
    return CorpusTermStatistics.from_texts(json.loads(line)["text"] for line in lines)


def test_plural_folding_changes_only_plain_plural_words() -> None:
    assert {word: fold_plural(word) for word in FOLDED} == FOLDED


def test_content_terms_are_folded_distinct_and_without_stopwords() -> None:
    assert {"the", "and", "what", "is", "it"} <= QUERY_STOPWORDS
    assert content_terms("the Tigers and the tiger TIGERS quokka a x") == ("tiger", "quokka")
    assert content_terms("Is isolation_forest:v004 active?")[0] == "isolation_forest:v004"
    assert content_terms("What is it?") == ()
    assert content_terms("") == ()


def test_a_plural_of_a_stopword_is_not_a_content_term() -> None:
    plurals = [
        word + "s"
        for word in sorted(QUERY_STOPWORDS)
        if word.isalpha() and fold_plural(word + "s") == word and word + "s" not in QUERY_STOPWORDS
    ]

    assert plurals != []
    assert all(content_terms(plural) == () for plural in plurals)


def test_text_terms_keep_identifiers_and_their_parts() -> None:
    terms = text_terms("Status: Active. isolation_forest:v004 made 3 Predictions.")

    assert terms == {
        "status",
        "active",
        "isolation_forest:v004",
        "isolation_forest",
        "v004",
        "made",
        "3",
        "prediction",
    }
    assert text_terms(RECORD_UUID) == {"8fef5c72", "cebb", "46f7", "bd5b", "3905df4dde22"}


def test_coverage_terms_do_not_change_the_keyword_tokenizer() -> None:
    tokens = tokenize_keyword_text("isolation_forest:v004 made Predictions.")

    assert tokens == ("isolation_forest:v004", "made", "predictions")


def test_corpus_statistics_count_documents_per_term() -> None:
    statistics = CorpusTermStatistics.from_texts(CORPUS)
    common = statistics.inverse_document_frequency("model")
    rare = statistics.inverse_document_frequency("v003")
    absent = statistics.inverse_document_frequency("zebra")

    assert statistics.document_count == 4
    assert statistics.document_frequency["model"] == 4
    assert statistics.document_frequency["prediction"] == 2
    assert statistics.document_frequency["v003"] == 1
    assert "zebra" not in statistics.document_frequency
    assert common == pytest.approx(math.log(1.0 + 0.5 / 4.5))
    assert rare == pytest.approx(math.log(1.0 + 3.5 / 1.5))
    assert absent == pytest.approx(math.log(1.0 + 4.5 / 0.5))
    assert absent > rare > common > 0.0


def test_coverage_is_the_weighted_share_of_question_terms_in_a_text() -> None:
    statistics = CorpusTermStatistics.from_texts(CORPUS)
    common = statistics.inverse_document_frequency("model")
    absent = statistics.inverse_document_frequency("zebra")
    common_words_only = statistics.coverage(
        query_terms=content_terms("zebra model status"),
        text=CORPUS[0],
    )

    assert statistics.coverage(query_terms=content_terms("v003 anomaly"), text=CORPUS[1]) == 1.0
    assert statistics.coverage(query_terms=content_terms("predictions"), text=CORPUS[2]) == 1.0
    assert statistics.coverage(query_terms=content_terms("zebra quokka"), text=CORPUS[0]) == 0.0
    assert common_words_only == round(2 * common / (2 * common + absent), 6)
    assert common_words_only < 0.1


def test_a_question_without_content_terms_is_covered_by_nothing() -> None:
    statistics = CorpusTermStatistics.from_texts(CORPUS)

    assert statistics.coverage(query_terms=content_terms("What is it?"), text=CORPUS[0]) == 0.0
    assert CorpusTermStatistics.from_texts([]).coverage(query_terms=(), text="") == 0.0


def test_search_protocol_names_the_coverage_key() -> None:
    assert SEARCH_OUTPUT_SCHEMA_VERSION == "search_results.v2"
    assert SEARCH_RESULT_COVERAGE_KEY == "query_term_coverage"


@pytest.mark.parametrize("mode", ["vector", "keyword", "hybrid"])
def test_search_script_gives_every_result_its_coverage(real_index: Path, mode: str) -> None:
    statistics = index_statistics(real_index)
    query = "evt_sample_001 zebra"

    for extra in ([], ["--rerank"]):
        result = run_search(
            "--json",
            f"--index-dir={real_index}",
            f"--query={query}",
            f"--mode={mode}",
            "--top-k=5",
            *extra,
        )
        document = json.loads(result.stdout)
        expected = [
            statistics.coverage(query_terms=content_terms(query), text=item["text"])
            for item in document["results"]
        ]

        assert result.returncode == 0, result.stderr
        assert document["schema_version"] == "search_results.v2"
        assert document["results"] != []
        assert [item[SEARCH_RESULT_COVERAGE_KEY] for item in document["results"]] == expected
        assert all(0.0 <= value <= 1.0 for value in expected)
        assert max(expected) > 0.0


def test_search_script_line_output_carries_the_coverage_too(real_index: Path) -> None:
    result = run_search(
        f"--index-dir={real_index}",
        "--query=evt_sample_001",
        "--mode=keyword",
        "--top-k=5",
    )
    records = [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]

    assert result.returncode == 0, result.stderr
    assert records != []
    assert all(record[SEARCH_RESULT_COVERAGE_KEY] == 1.0 for record in records)


def test_an_unrelated_question_has_no_coverage_in_any_result(real_index: Path) -> None:
    result = run_search(
        "--json",
        f"--index-dir={real_index}",
        "--query=What is the capital of France?",
        "--mode=vector",
        "--top-k=5",
    )
    document = json.loads(result.stdout)

    assert result.returncode == 0, result.stderr
    assert document["results"] != []
    assert all(item[SEARCH_RESULT_COVERAGE_KEY] == 0.0 for item in document["results"])


def test_the_term_rule_name_changes_whenever_the_terms_of_a_text_change() -> None:
    # The index build stores document frequencies under TERM_RULE_VERSION and a
    # search trusts them only under the same name. When this digest changes,
    # text_terms gives other terms for the same text: give the rule a new name
    # and pin the new digest with it.
    texts = [
        "Status: Active. isolation_forest:v004 made 3 Predictions.",
        "Drift statuses, schemas and classes; a bus, an analysis, canvas boxes.",
        "feature_schema_v003 events_sample user_001 00181a39-fb72-4781-a1b9-140ff4509013",
        "Caf" + chr(0xE9) + " NA" + chr(0xCF) + "VE stra" + chr(0xDF) + "e 12.5% it's",
        "Promoted at 2026-11-16T04:18:54Z by run_7.",
    ]
    terms = [sorted(text_terms(text)) for text in texts]
    digest = hashlib.sha256(json.dumps(terms).encode("utf-8")).hexdigest()

    assert TERM_RULE_VERSION == "terms_v1"
    assert digest == "e60c26a4090fe2522aab6a869d0eee57a5818603a0b7f5f001af69f07b31873c"

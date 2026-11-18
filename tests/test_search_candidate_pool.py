"""Tests for how many candidates a search fetches before it returns its results."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from pydantic import ValidationError

from project5_ai.api.schemas import RetrieveRequest
from project5_ai.retrieval import reranker as reranker_module

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "search_vector_index.py"


def load_script_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("search_vector_index_script", SCRIPT_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError("Unable to load search_vector_index.py module.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def payload(document_id: str, score: float, text: str, source_project: str) -> dict[str, Any]:
    return {
        "document_id": document_id,
        "score": score,
        "text": text,
        "metadata": {
            "source_project": source_project,
            "source_entity": "records",
            "source_record_id": document_id,
            "domain_tag": "any",
        },
    }


def test_a_search_with_the_reranker_fetches_twice_what_it_returns() -> None:
    module = load_script_module()

    assert module.RERANK_CANDIDATE_FACTOR == 2
    assert module.candidate_pool_size(top_k=5, rerank=True) == 10
    assert module.candidate_pool_size(top_k=1, rerank=True) == 2
    assert module.candidate_pool_size(top_k=5, rerank=False) == 5


def test_without_the_reranker_the_results_are_returned_as_they_came() -> None:
    module = load_script_module()
    payloads = [payload(f"record_{number}", 1.0 / number, "text", "project1") for number in (1, 2)]

    assert module.maybe_rerank_payloads(
        query="anything",
        payloads=payloads,
        enabled=False,
        top_k=1,
    ) == payloads


def test_the_reranker_can_bring_in_a_candidate_from_below_the_cut() -> None:
    module = load_script_module()
    question = "Which anomaly predictions are there for product entities?"
    fetched = [
        payload("user_1", 0.016393, "User 1 has a favorite product category.", "project1"),
        payload("user_2", 0.016129, "User 2 has a favorite product category.", "project1"),
        payload("user_3", 0.015873, "User 3 has a favorite product category.", "project1"),
        payload(
            "prediction_1",
            0.015625,
            "Prediction for a product entity. Anomaly label: anomaly.",
            "project4",
        ),
    ]

    returned = module.maybe_rerank_payloads(
        query=question,
        payloads=fetched,
        enabled=True,
        top_k=2,
    )

    assert module.infer_rerank_route(question) == "anomaly_search"
    assert len(returned) == 2
    assert [item["rerank_rank"] for item in returned] == [1, 2]
    assert "prediction_1" in [item["document_id"] for item in returned]
    assert all(0.0 <= item["score"] <= 1.0 for item in returned)
    assert all(item["score"] == item["rerank_score"] for item in returned)
    assert all(
        item["rerank_explanation"]["weights"]["source_priority"] == 0.0 for item in returned
    )


def test_the_best_candidate_of_a_search_with_the_reranker_scores_at_least_its_similarity_weight(
) -> None:
    module = load_script_module()
    fetched = [
        payload("record_1", 22.5, "nothing in common", "project1"),
        payload("record_2", 4.5, "nothing in common either", "project1"),
    ]

    returned = module.maybe_rerank_payloads(
        query="zzquestion",
        payloads=fetched,
        enabled=True,
        top_k=2,
    )

    assert [item["document_id"] for item in returned] == ["record_1", "record_2"]
    assert returned[0]["score"] == round(0.55 / 0.85, 12)
    assert returned[1]["score"] == round(0.55 / 0.85 * 0.2, 12)


def many_payloads(count: int) -> list[dict[str, Any]]:
    return [
        payload(f"record_{number:03d}", 1.0 / (60 + number), f"text number {number}", "project4")
        for number in range(1, count + 1)
    ]


def test_the_pool_at_the_smallest_and_the_largest_top_k_the_api_accepts() -> None:
    module = load_script_module()
    largest = RetrieveRequest.model_fields["top_k"].metadata
    limits = {type(item).__name__: item for item in largest}

    assert (limits["Ge"].ge, limits["Le"].le) == (1, 50)
    assert module.candidate_pool_size(top_k=1, rerank=True) == 2
    assert module.candidate_pool_size(top_k=50, rerank=True) == 100
    with pytest.raises(ValidationError):
        RetrieveRequest(query="anything", top_k=51)
    with pytest.raises(ValidationError):
        RetrieveRequest(query="anything", top_k=0)

    one = module.maybe_rerank_payloads(
        query="text number",
        payloads=many_payloads(2),
        enabled=True,
        top_k=1,
    )
    fifty = module.maybe_rerank_payloads(
        query="text number",
        payloads=many_payloads(100),
        enabled=True,
        top_k=50,
    )

    assert [item["document_id"] for item in one] == ["record_001"]
    assert len(fifty) == 50
    assert [item["rerank_rank"] for item in fifty] == list(range(1, 51))
    assert [item["document_id"] for item in fifty] == [
        f"record_{number:03d}" for number in range(1, 51)
    ]


def run_stage(name: str, *arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, f"scripts/{name}.py", *arguments],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )


@pytest.fixture(scope="module")
def sample_index(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Build an index from the committed sample through the stage scripts."""
    root = tmp_path_factory.mktemp("candidate_pool")
    steps = (
        ("extract_sources", "--mode", "sample", "--output", str(root / "extract.jsonl")),
        (
            "generate_documents",
            "--input",
            str(root / "extract.jsonl"),
            "--output",
            str(root / "documents.jsonl"),
        ),
        (
            "validate_documents",
            "--input",
            str(root / "documents.jsonl"),
            "--output",
            str(root / "validated.jsonl"),
        ),
        (
            "chunk_documents",
            "--input",
            str(root / "validated.jsonl"),
            "--output",
            str(root / "chunks.jsonl"),
        ),
        (
            "incremental_index",
            "--chunks",
            str(root / "chunks.jsonl"),
            "--index-dir",
            str(root / "vector_index"),
            "--state-dir",
            str(root / "state"),
        ),
    )
    for name, *arguments in steps:
        result = run_stage(name, *arguments)
        assert result.returncode == 0, (name, result.stderr)
    return root / "vector_index"


@pytest.mark.parametrize("mode", ["hybrid", "vector", "keyword"])
@pytest.mark.parametrize("top_k", [1, 50])
def test_the_real_search_runs_at_both_edges_and_returns_at_most_top_k(
    sample_index: Path,
    mode: str,
    top_k: int,
) -> None:
    result = run_stage(
        "search_vector_index",
        "--index-dir",
        str(sample_index),
        "--query",
        "Which event shows user_001 viewed sku_001?",
        "--mode",
        mode,
        "--top-k",
        str(top_k),
        "--rerank",
        "--json",
    )
    output = json.loads(result.stdout)

    assert result.returncode == 0, result.stderr
    assert (output["top_k"], output["rerank"]) == (top_k, True)
    assert 1 <= len(output["results"]) <= top_k
    assert len(output["results"]) == min(top_k, 2)
    assert [item["rerank_rank"] for item in output["results"]] == list(
        range(1, len(output["results"]) + 1)
    )


def test_the_explanation_still_lists_five_parts_and_the_default_path_reads_no_clock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = load_script_module()

    class NoClock(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> datetime:
            raise AssertionError("the default rerank path must not read the clock")

    monkeypatch.setattr(reranker_module, "datetime", NoClock)

    returned = module.maybe_rerank_payloads(
        query="text number",
        payloads=many_payloads(4),
        enabled=True,
        top_k=2,
    )
    explanation = returned[0]["rerank_explanation"]

    assert sorted(explanation) == [
        "freshness_score",
        "keyword_overlap_score",
        "matched_keywords",
        "route_match_score",
        "similarity_score",
        "source_priority_score",
        "weights",
    ]
    assert sorted(explanation["weights"]) == [
        "freshness",
        "keyword_overlap",
        "route_match",
        "similarity",
        "source_priority",
    ]
    assert (explanation["freshness_score"], explanation["source_priority_score"]) == (0.0, 0.0)
    assert (explanation["weights"]["freshness"], explanation["weights"]["source_priority"]) == (
        0.0,
        0.0,
    )
    assert explanation["similarity_score"] == 1.0
    with pytest.raises(AssertionError, match="must not read the clock"):
        reranker_module.rerank_candidates(
            query="text number",
            candidates=[
                reranker_module.RerankCandidate(
                    document_id="record_1",
                    text="text number 1",
                    score=0.5,
                    metadata={},
                )
            ],
            config=reranker_module.RerankingConfig(
                weights=reranker_module.RerankWeights(freshness=0.1)
            ),
        )

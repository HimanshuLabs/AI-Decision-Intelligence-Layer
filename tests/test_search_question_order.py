"""Tests for the order of search results: named records, whole-question records, summaries.

The real search script is run on a small index written to a temporary
directory, in keyword mode, so no vector decides the order.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from project5_ai.indexing.index_snapshot import write_index_snapshot

SCRIPT = Path("scripts/search_vector_index.py")

USER = (
    "Real-time-personalization-pipeline user feature record {n} from user_features. "
    "User id: {n}. Event count: 9. Product view count: 9. Engagement score: 9."
)
PRODUCT = (
    "Batch-Lakehouse-Marketing-Analytics product sales record {n} from mart_product_sales. "
    "Product id: {n}. Product category: books. Product revenue: INR 9.00. Product units: 9."
)
PREDICTION_PRODUCT = (
    "ML-Pipeline-Anomaly-Detection prediction record p{n} from prediction_outputs. "
    "Entity type: product. Entity id: {n}. Label: anomaly."
)
DRIFT = (
    "ML-Pipeline-Anomaly-Detection observability event d1 from drift_validation_rollback. "
    "Event type: drift. Subject: product_view_count. Status: normal."
)
SUMMARY = (
    "Batch-Lakehouse-Marketing-Analytics KPI summary product_categories_compared: product "
    "categories. In order of revenue, top first. books: INR 9.00."
)
TEXTS = (
    *[USER.format(n=n) for n in range(1, 13)],
    *[PRODUCT.format(n=n) for n in (9, 20, 21, 22, 23, 24, 25, 26)],
    PREDICTION_PRODUCT.format(n=77),
    DRIFT,
    SUMMARY,
)


@pytest.fixture(scope="module")
def index_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    lines = [
        json.dumps(
            {
                "document_id": f"chunk_{number:03d}",
                "text": text,
                "metadata": {"source_record_id": f"rec_{number:03d}"},
            }
        )
        + "\n"
        for number, text in enumerate(TEXTS, start=1)
    ]
    path = tmp_path_factory.mktemp("order") / "vector_index"
    write_index_snapshot(
        path,
        vectors=np.zeros((len(lines), 4), dtype=np.float64),
        document_lines=lines,
        manifest={
            "embedding_model": "deterministic-hash-embedding",
            "embedding_model_version": "local-v001",
            "backend_name": "local_numpy",
            "collection_name": "project5_local",
            "dimension": 4,
            "index_version": "local-index-v001",
            "vector_count": len(lines),
            "vector_dtype": "float64",
        },
    )
    return path


def search(index_dir: Path, query: str, *, top_k: int = 3, rerank: bool = True) -> list[Any]:
    command = [
        sys.executable,
        str(SCRIPT),
        "--index-dir",
        str(index_dir),
        "--mode",
        "keyword",
        "--top-k",
        str(top_k),
        "--json",
        "--query",
        query,
    ]
    if rerank:
        command.append("--rerank")
    completed = subprocess.run(command, capture_output=True, text=True, check=True)
    return json.loads(completed.stdout)["results"]


def test_the_record_of_a_named_id_comes_first(index_dir: Path) -> None:
    results = search(index_dir, "How engaged is user 9?")

    assert "User id: 9." in results[0]["text"]
    assert results[0]["named_first"] is True
    # product 9 holds the number and is not the user: it is not placed first
    assert all("named_first" not in result for result in results[1:])
    assert len(results) == 3


def test_a_named_id_that_no_record_holds_leaves_the_results_as_they_are(
    index_dir: Path,
) -> None:
    results = search(index_dir, "How engaged is user 999?")

    assert results
    assert all("named_first" not in result for result in results)


def test_a_record_that_holds_the_whole_question_comes_before_one_that_repeats_a_word(
    index_dir: Path,
) -> None:
    # "anomalous" meets "anomaly" by the question rule; only the prediction holds both terms
    results = search(index_dir, "Show me an anomalous product.")

    assert "prediction record" in results[0]["text"]
    assert results[0]["query_term_coverage"] == 1.0
    assert all(result["query_term_coverage"] < 1.0 for result in results[1:])


def test_neighbouring_words_find_the_record_that_writes_them_as_one_name(
    index_dir: Path,
) -> None:
    results = search(index_dir, "Did the product view count drift?")

    assert "Subject: product_view_count." in results[0]["text"]
    assert results[0]["query_term_coverage"] == 1.0


def test_a_totals_question_is_searched_in_the_summary_records_only(index_dir: Path) -> None:
    results = search(index_dir, "Which product category has the most revenue?", top_k=5)

    assert [("KPI summary" in result["text"]) for result in results] == [True]
    # "most" is no part of the coverage
    assert results[0]["query_term_coverage"] == 1.0


def test_a_totals_question_about_nothing_a_summary_holds_gets_no_whole_question_record(
    index_dir: Path,
) -> None:
    results = search(index_dir, "Which user has the most events?", top_k=5)

    assert all("KPI summary" in result["text"] for result in results)
    assert all(result["query_term_coverage"] < 1.0 for result in results)


def test_the_order_holds_without_the_reranker_too(index_dir: Path) -> None:
    results = search(index_dir, "How engaged is user 9?", rerank=False)

    assert "User id: 9." in results[0]["text"]


SUMMARY_TEXTS = (
    "Batch-Lakehouse-Marketing-Analytics campaign performance record 11 from "
    "mart_campaign_performance. Campaign id: 11. Ad spend: INR 0.00. "
    "Return on ad spend (ROAS): not defined (no ad spend).",
    "Batch-Lakehouse-Marketing-Analytics campaign performance record 12 from "
    "mart_campaign_performance. Campaign id: 12. Ad spend: INR 5.00. "
    "Return on ad spend (ROAS): 2.0000.",
    "Batch-Lakehouse-Marketing-Analytics KPI summary campaign_channel_email: marketing "
    "channel email. Ad spend: INR 5.00. Return on ad spend (ROAS): 2.0000.",
    "Batch-Lakehouse-Marketing-Analytics KPI summary campaign_totals: marketing campaign "
    "totals. Total ad spend: INR 5.00. Overall return on ad spend (ROAS): 1.6307.",
    "Batch-Lakehouse-Marketing-Analytics KPI summary funnel_totals: funnel totals. "
    "Sessions: 9. The ad channel is not part of it.",
    *[USER.format(n=n) for n in range(1, 9)],
)


@pytest.fixture(scope="module")
def summary_index_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    lines = [
        json.dumps(
            {
                "document_id": f"chunk_{number:03d}",
                "text": text,
                "metadata": {"source_record_id": f"rec_{number:03d}"},
            }
        )
        + "\n"
        for number, text in enumerate(SUMMARY_TEXTS, start=1)
    ]
    path = tmp_path_factory.mktemp("summaries") / "vector_index"
    write_index_snapshot(
        path,
        vectors=np.zeros((len(lines), 4), dtype=np.float64),
        document_lines=lines,
        manifest={
            "embedding_model": "deterministic-hash-embedding",
            "embedding_model_version": "local-v001",
            "backend_name": "local_numpy",
            "collection_name": "project5_local",
            "dimension": 4,
            "index_version": "local-index-v001",
            "vector_count": len(lines),
            "vector_dtype": "float64",
        },
    )
    return path


def test_a_question_that_names_no_id_gets_the_summary_of_the_whole_source_first(
    summary_index_dir: Path,
) -> None:
    results = search(summary_index_dir, "What is the return on ad spend?", top_k=4)

    assert [result["query_term_coverage"] for result in results] == [1.0, 1.0, 1.0, 1.0]
    assert "KPI summary campaign_totals:" in results[0]["text"]
    assert "KPI summary campaign_channel_email:" in results[1]["text"]
    assert all("campaign performance record" in result["text"] for result in results[2:])


def test_a_summary_that_holds_only_a_part_of_the_question_is_not_moved(
    summary_index_dir: Path,
) -> None:
    results = search(summary_index_dir, "What is the return on ad spend?", top_k=5)

    # funnel_totals holds "ad" and nothing else of the question: it stays below
    assert "KPI summary funnel_totals:" in results[4]["text"]
    assert results[4]["query_term_coverage"] < 1.0


def test_a_question_that_names_an_id_keeps_the_record_of_that_id_first(
    summary_index_dir: Path,
) -> None:
    results = search(summary_index_dir, "What is the return on ad spend of campaign 12?")

    assert "Campaign id: 12." in results[0]["text"]
    assert results[0]["named_first"] is True

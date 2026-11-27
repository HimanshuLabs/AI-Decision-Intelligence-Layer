"""Tests for heuristic reranking in the local search CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from project5_ai.embeddings import deterministic_text_embedding


def write_rerank_mode_index(index_dir: Path) -> None:
    """Write a tiny index where reranking can promote better evidence."""
    index_dir.mkdir(parents=True)

    query = "revenue anomaly caused by campaign change"
    dimension = 64
    same_query_vector = deterministic_text_embedding(query, dimension=dimension)

    np.save(
        index_dir / "vectors.npy",
        np.asarray([same_query_vector, same_query_vector], dtype=np.float64),
    )

    common_metadata = {
        "source_system": "local_file",
        "event_timestamp": "2026-06-17T08:30:00+00:00",
        "ingestion_timestamp": "2026-06-17T12:29:11+00:00",
        "schema_version": "source_schema_v001",
        "source_document_hash": "a" * 64,
        "chunk_hash": "b" * 64,
        "embedding_model": "deterministic-hash-embedding",
        "embedding_model_version": "local-v001",
    }

    documents = [
        {
            "document_id": "chunk_project1_generic",
            "text": "Real-time-personalization-pipeline streaming event context for product "
                "sku_001.",
            "metadata": {
                **common_metadata,
                "source_project": "project1",
                "source_entity": "events_sample",
                "source_record_id": "evt_001",
                "domain_tag": "streaming_events",
            },
        },
        {
            "document_id": "chunk_project4_anomaly",
            "text": (
                "ML-Pipeline-Anomaly-Detection anomaly record explains revenue anomaly caused by "
                "campaign change."
            ),
            "metadata": {
                **common_metadata,
                "source_project": "project4",
                "source_entity": "model_anomalies",
                "source_record_id": "anomaly_001",
                "domain_tag": "ml_anomaly_detection",
            },
        },
    ]

    with (index_dir / "documents.jsonl").open("w", encoding="utf-8") as file:
        for document in documents:
            file.write(json.dumps(document, sort_keys=True) + "\n")

    manifest = {
        "collection_name": "project5_test",
        "dimension": dimension,
        "embedding_model_version": "local-v001",
        "files": {
            "vectors": "vectors.npy",
            "documents": "documents.jsonl",
        },
    }
    (index_dir / "manifest.json").write_text(
        json.dumps(manifest, sort_keys=True),
        encoding="utf-8",
    )


def run_search_cli(*args: str) -> subprocess.CompletedProcess[str]:
    """Run the local search CLI."""
    return subprocess.run(
        [sys.executable, "scripts/search_vector_index.py", *args],
        check=False,
        capture_output=True,
        text=True,
    )


def parse_json_results(output: str) -> list[dict[str, object]]:
    """Parse JSON result lines from CLI output."""
    return [
        json.loads(line)
        for line in output.splitlines()
        if line.startswith("{")
    ]


def test_search_cli_help_exposes_rerank_flag() -> None:
    result = run_search_cli("--help")

    assert result.returncode == 0
    assert "--rerank" in result.stdout


def test_search_cli_vector_mode_reranks_with_explanation_fields(tmp_path: Path) -> None:
    index_dir = tmp_path / "vector_index"
    write_rerank_mode_index(index_dir)

    result = run_search_cli(
        "--index-dir",
        str(index_dir),
        "--query",
        "revenue anomaly caused by campaign change",
        "--top-k",
        "5",
        "--mode",
        "vector",
        "--rerank",
    )

    assert result.returncode == 0, result.stderr
    assert "rerank=true" in result.stdout
    assert "results=2" in result.stdout

    records = parse_json_results(result.stdout)

    assert records[0]["document_id"] == "chunk_project4_anomaly"
    assert records[0]["search_mode"] == "vector"
    assert records[0]["reranked"] is True
    assert records[0]["rerank_rank"] == 1
    assert records[0]["rerank_route"] == "anomaly_search"
    assert records[0]["score"] == records[0]["rerank_score"]
    assert records[0]["original_score"] == 1.0
    assert records[0]["rerank_explanation"]["route_match_score"] == 1.0
    assert "anomaly" in records[0]["rerank_explanation"]["matched_keywords"]


def test_search_cli_hybrid_mode_reranks_after_fusion(tmp_path: Path) -> None:
    index_dir = tmp_path / "vector_index"
    write_rerank_mode_index(index_dir)

    result = run_search_cli(
        "--index-dir",
        str(index_dir),
        "--query",
        "revenue anomaly caused by campaign change",
        "--top-k",
        "5",
        "--mode",
        "hybrid",
        "--rerank",
    )

    assert result.returncode == 0, result.stderr
    assert "backend=hybrid_local" in result.stdout
    assert "mode=hybrid" in result.stdout
    assert "rerank=true" in result.stdout

    records = parse_json_results(result.stdout)

    assert records[0]["document_id"] == "chunk_project4_anomaly"
    assert records[0]["search_mode"] == "hybrid"
    assert records[0]["reranked"] is True
    assert records[0]["rerank_rank"] == 1
    assert records[0]["rerank_route"] == "anomaly_search"
    assert "fused_score" in records[0]
    assert "rerank_explanation" in records[0]

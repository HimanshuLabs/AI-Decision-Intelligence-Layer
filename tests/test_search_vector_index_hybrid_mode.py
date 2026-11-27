"""Tests for hybrid mode in the local vector index search CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np


def write_hybrid_mode_index(index_dir: Path) -> None:
    """Write a tiny local vector index snapshot with readable text."""
    index_dir.mkdir(parents=True)

    vectors = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    np.save(index_dir / "vectors.npy", vectors)

    required_metadata = {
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
            "document_id": "chunk_evt_sample_001",
            "text": (
                "Real-time-personalization-pipeline streaming event evt_sample_001 product_view "
                "for product sku_001."
            ),
            "metadata": {
                **required_metadata,
                "source_project": "project1",
                "source_entity": "events_sample",
                "source_record_id": "evt_sample_001",
                "domain_tag": "streaming_events",
            },
        },
        {
            "document_id": "chunk_model_v002_rollback",
            "text": (
                "ML-Pipeline-Anomaly-Detection anomaly model version v002 rollback validation "
                "for production model safety."
            ),
            "metadata": {
                **required_metadata,
                "source_project": "project4",
                "source_entity": "model_registry",
                "source_record_id": "model_v002",
                "domain_tag": "ml_anomaly_detection",
            },
        },
    ]

    with (index_dir / "documents.jsonl").open("w", encoding="utf-8") as file:
        for document in documents:
            file.write(json.dumps(document, sort_keys=True) + "\n")

    manifest = {
        "collection_name": "project5_test",
        "dimension": 3,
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


def test_search_cli_hybrid_mode_returns_fused_channel_traces(
    tmp_path: Path,
) -> None:
    index_dir = tmp_path / "vector_index"
    write_hybrid_mode_index(index_dir)

    result = run_search_cli(
        "--index-dir",
        str(index_dir),
        "--query",
        "model version v002 anomaly rollback",
        "--top-k",
        "5",
        "--mode",
        "hybrid",
    )

    assert result.returncode == 0, result.stderr
    assert "backend=hybrid_local" in result.stdout
    assert "mode=hybrid" in result.stdout
    assert "vector_results=" in result.stdout
    assert "keyword_results=" in result.stdout

    records = parse_json_results(result.stdout)

    assert records
    assert all(record["search_mode"] == "hybrid" for record in records)

    target = next(
        record
        for record in records
        if record["document_id"] == "chunk_model_v002_rollback"
    )
    assert target["fused_score"] == target["score"]
    assert "keyword" in target["matched_channels"]
    assert target["keyword_rank"] == 1
    assert target["keyword_score"] is not None
    assert target["score_details"]["keyword"]["matched_terms"]


def test_search_cli_hybrid_mode_respects_source_project_filter(
    tmp_path: Path,
) -> None:
    index_dir = tmp_path / "vector_index"
    write_hybrid_mode_index(index_dir)

    result = run_search_cli(
        "--index-dir",
        str(index_dir),
        "--query",
        "evt_sample_001 model version v002 rollback",
        "--top-k",
        "5",
        "--mode",
        "hybrid",
        "--source-project",
        "project4",
    )

    assert result.returncode == 0, result.stderr

    records = parse_json_results(result.stdout)

    assert len(records) == 1
    assert records[0]["document_id"] == "chunk_model_v002_rollback"
    assert records[0]["metadata"]["source_project"] == "project4"
    assert records[0]["search_mode"] == "hybrid"

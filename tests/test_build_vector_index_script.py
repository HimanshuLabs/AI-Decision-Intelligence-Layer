"""Tests for the local vector index build script."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np


def build_metadata(**overrides) -> dict[str, object]:
    values: dict[str, object] = {
        "source_project": "project4",
        "source_system": "local_file",
        "source_entity": "anomaly_predictions",
        "source_record_id": "prediction_001",
        "event_timestamp": "2026-06-17T08:30:00+00:00",
        "ingestion_timestamp": "2026-06-17T12:29:11.540841+00:00",
        "schema_version": "source_schema_v001",
        "source_document_hash": "24cf5dfc6f45ebdbf678d5f6aa5de390b5e162f36e374eb1534eeb3aff492546",
        "chunk_hash": "498f2e7bda2dc7fc2638282858bf5240cf727320dbb8156b521507bfb5a0bfb7",
        "embedding_model": "deterministic-hash-embedding",
        "embedding_model_version": "local-v001",
        "domain_tag": "ml_anomalies",
        "pipeline_run_id": "local_project4_adapter",
    }
    values.update(overrides)
    return values


def build_embedding_record(
    *,
    input_id: str,
    vector: list[float],
    metadata: dict[str, object],
    text: str | None = None,
) -> dict[str, object]:
    record: dict[str, object] = {
        "created_at": "2026-06-18T03:20:16.103287+00:00",
        "dimension": len(vector),
        "input_id": input_id,
        "metadata": metadata,
        "model_name": "deterministic-hash-embedding",
        "model_version": "local-v001",
        "provider_name": "deterministic",
        "text_hash": "4ea972890603809044094ef101d4aed673a81fa6906a46e74bc7ab71917fb2dc",
        "vector": vector,
    }

    if text is not None:
        record["text"] = text

    return record


def write_jsonl(path: Path, records: list[dict[str, object]]) -> None:
    path.write_text(
        "".join(f"{json.dumps(record, sort_keys=True)}\n" for record in records),
        encoding="utf-8",
    )


def run_build_script(input_path: Path, index_dir: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            "scripts/build_vector_index.py",
            "--input",
            str(input_path),
            "--index-dir",
            str(index_dir),
            "--collection-name",
            "project5_local",
        ],
        check=False,
        capture_output=True,
        text=True,
    )


def test_build_vector_index_script_writes_vectors_documents_and_manifest(
    tmp_path: Path,
) -> None:
    input_path = tmp_path / "embeddings.jsonl"
    index_dir = tmp_path / "vector_index"

    write_jsonl(
        input_path,
        [
            build_embedding_record(
                input_id="chunk_anomaly_001",
                vector=[1.0, 0.0, 0.0],
                text="ML-Pipeline-Anomaly-Detection detected an anomaly for user activity.",
                metadata=build_metadata(source_record_id="prediction_001"),
            ),
            build_embedding_record(
                input_id="chunk_stream_001",
                vector=[0.0, 1.0, 0.0],
                text="Real-time-personalization-pipeline captured a normal streaming event.",
                metadata=build_metadata(
                    source_project="project1",
                    source_entity="events_sample",
                    source_record_id="evt_001",
                    domain_tag="streaming_events",
                ),
            ),
        ],
    )

    result = run_build_script(input_path, index_dir)

    assert result.returncode == 0, result.stderr
    assert "indexed_embeddings=2" in result.stdout
    assert "collection=project5_local" in result.stdout
    assert "dimension=3" in result.stdout

    vectors_path = index_dir / "vectors.npy"
    documents_path = index_dir / "documents.jsonl"
    manifest_path = index_dir / "manifest.json"

    assert vectors_path.exists()
    assert documents_path.exists()
    assert manifest_path.exists()

    vectors = np.load(vectors_path)
    assert vectors.shape == (2, 3)
    assert vectors.dtype == np.float64

    documents = [
        json.loads(line)
        for line in documents_path.read_text(encoding="utf-8").splitlines()
    ]
    assert [document["document_id"] for document in documents] == [
        "chunk_anomaly_001",
        "chunk_stream_001",
    ]
    assert documents[0]["text"] == (
        "ML-Pipeline-Anomaly-Detection detected an anomaly for user activity."
    )
    assert documents[0]["metadata"]["source_project"] == "project4"
    assert documents[1]["metadata"]["source_project"] == "project1"

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["collection_name"] == "project5_local"
    assert manifest["backend_name"] == "local_numpy"
    assert manifest["vector_count"] == 2
    assert manifest["dimension"] == 3
    assert manifest["embedding_model"] == "deterministic-hash-embedding"
    assert manifest["embedding_model_version"] == "local-v001"
    assert manifest["embedding_provider"] == "deterministic"
    assert manifest["files"]["vectors"] == "vectors.npy"
    assert manifest["files"]["documents"] == "documents.jsonl"
    assert manifest["source_input"] == "embeddings.jsonl"
    assert manifest["input_sha256"]


def test_build_vector_index_script_rejects_dimension_mismatch(tmp_path: Path) -> None:
    input_path = tmp_path / "bad_embeddings.jsonl"
    index_dir = tmp_path / "vector_index"

    write_jsonl(
        input_path,
        [
            build_embedding_record(
                input_id="chunk_good",
                vector=[1.0, 0.0, 0.0],
                metadata=build_metadata(source_record_id="prediction_001"),
            ),
            build_embedding_record(
                input_id="chunk_bad",
                vector=[1.0, 0.0],
                metadata=build_metadata(source_record_id="prediction_002"),
            ),
        ],
    )

    result = run_build_script(input_path, index_dir)

    assert result.returncode != 0
    assert "dimension mismatch" in result.stderr
    assert not (index_dir / "vectors.npy").exists()
    assert not (index_dir / "documents.jsonl").exists()
    assert not (index_dir / "manifest.json").exists()


def test_build_vector_index_script_rejects_empty_embedding_file(tmp_path: Path) -> None:
    input_path = tmp_path / "empty_embeddings.jsonl"
    index_dir = tmp_path / "vector_index"
    input_path.write_text("", encoding="utf-8")

    result = run_build_script(input_path, index_dir)

    assert result.returncode != 0
    assert "no embeddings found" in result.stderr
    assert not index_dir.exists()

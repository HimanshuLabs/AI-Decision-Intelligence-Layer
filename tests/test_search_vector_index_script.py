"""Tests for the local vector index search script."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from project5_ai.embeddings import deterministic_text_embedding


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
        "embedding_provider": "deterministic",
        "domain_tag": "ml_anomalies",
        "pipeline_run_id": "local_project4_adapter",
    }
    values.update(overrides)
    return values


def write_index(
    index_dir: Path,
    *,
    documents: list[dict[str, object]],
    vectors: list[tuple[float, ...]],
    dimension: int = 64,
) -> None:
    index_dir.mkdir(parents=True, exist_ok=True)

    np.save(index_dir / "vectors.npy", np.asarray(vectors, dtype=np.float64))

    with (index_dir / "documents.jsonl").open("w", encoding="utf-8") as file:
        for document in documents:
            file.write(f"{json.dumps(document, sort_keys=True)}\n")

    manifest = {
        "backend_name": "local_numpy",
        "collection_name": "project5_local",
        "created_at": "2026-06-18T04:13:04.214392+00:00",
        "dimension": dimension,
        "embedding_model": "deterministic-hash-embedding",
        "embedding_model_version": "local-v001",
        "embedding_provider": "deterministic",
        "files": {
            "documents": "documents.jsonl",
            "vectors": "vectors.npy",
        },
        "input_sha256": "a" * 64,
        "source_input": "data/generated/embeddings.jsonl",
        "vector_count": len(documents),
        "vector_dtype": "float64",
    }
    (index_dir / "manifest.json").write_text(
        json.dumps(manifest, sort_keys=True),
        encoding="utf-8",
    )


def run_search_script(
    index_dir: Path,
    *,
    query: str,
    top_k: int = 5,
    filters: str | None = None,
) -> subprocess.CompletedProcess[str]:
    command = [
        sys.executable,
        "scripts/search_vector_index.py",
        "--index-dir",
        str(index_dir),
        "--query",
        query,
        "--top-k",
        str(top_k),
    ]

    if filters is not None:
        command.extend(["--filter", filters])

    return subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
    )


def parse_json_result_lines(stdout: str) -> list[dict[str, object]]:
    return [
        json.loads(line)
        for line in stdout.splitlines()
        if line.startswith("{")
    ]


def test_search_vector_index_script_returns_ranked_json_results(tmp_path: Path) -> None:
    index_dir = tmp_path / "vector_index"
    query = "show anomalies detected by ML pipeline"
    dimension = 64

    exact_vector = deterministic_text_embedding(query, dimension=dimension)
    related_vector = deterministic_text_embedding(
        "ML pipeline anomaly investigation",
        dimension=dimension,
    )
    unrelated_vector = deterministic_text_embedding(
        "customer clicked product in streaming event",
        dimension=dimension,
    )

    write_index(
        index_dir,
        documents=[
            {
                "document_id": "chunk_anomaly_exact",
                "text": "ML-Pipeline-Anomaly-Detection detected an anomaly in the ML pipeline "
                    "output.",
                "metadata": build_metadata(source_record_id="prediction_exact"),
            },
            {
                "document_id": "chunk_anomaly_related",
                "text": "ML-Pipeline-Anomaly-Detection anomaly investigation context.",
                "metadata": build_metadata(source_record_id="prediction_related"),
            },
            {
                "document_id": "chunk_stream_event",
                "text": "Real-time-personalization-pipeline streaming event context.",
                "metadata": build_metadata(
                    source_project="project1",
                    source_entity="events_sample",
                    source_record_id="evt_001",
                    domain_tag="streaming_events",
                ),
            },
        ],
        vectors=[exact_vector, related_vector, unrelated_vector],
        dimension=dimension,
    )

    result = run_search_script(index_dir, query=query, top_k=2)

    assert result.returncode == 0, result.stderr
    assert "query=\"show anomalies detected by ML pipeline\"" in result.stdout
    assert "collection=project5_local" in result.stdout
    assert "results=2" in result.stdout

    results = parse_json_result_lines(result.stdout)

    assert [item["document_id"] for item in results] == [
        "chunk_anomaly_exact",
        "chunk_anomaly_related",
    ]
    assert results[0]["score"] == 1.0
    assert results[0]["text"] == (
        "ML-Pipeline-Anomaly-Detection detected an anomaly in the ML pipeline output."
    )
    assert results[0]["metadata"]["source_project"] == "project4"
    assert results[0]["metadata"]["source_record_id"] == "prediction_exact"
    assert "vector" not in results[0]


def test_search_vector_index_script_applies_metadata_filter(tmp_path: Path) -> None:
    index_dir = tmp_path / "vector_index"
    query = "show anomalies detected by ML pipeline"
    dimension = 64

    vector = deterministic_text_embedding(query, dimension=dimension)

    write_index(
        index_dir,
        documents=[
            {
                "document_id": "chunk_project4_anomaly",
                "text": "ML-Pipeline-Anomaly-Detection anomaly context.",
                "metadata": build_metadata(source_project="project4"),
            },
            {
                "document_id": "chunk_project1_event",
                "text": "Real-time-personalization-pipeline streaming context.",
                "metadata": build_metadata(
                    source_project="project1",
                    source_entity="events_sample",
                    source_record_id="evt_001",
                    domain_tag="streaming_events",
                ),
            },
        ],
        vectors=[vector, vector],
        dimension=dimension,
    )

    result = run_search_script(
        index_dir,
        query=query,
        top_k=5,
        filters="source_project=project1",
    )

    assert result.returncode == 0, result.stderr
    assert "results=1" in result.stdout

    results = parse_json_result_lines(result.stdout)

    assert [item["document_id"] for item in results] == ["chunk_project1_event"]
    assert results[0]["metadata"]["source_project"] == "project1"


def test_search_vector_index_script_returns_zero_results_for_unmatched_filter(
    tmp_path: Path,
) -> None:
    index_dir = tmp_path / "vector_index"
    query = "show anomalies detected by ML pipeline"
    dimension = 64

    write_index(
        index_dir,
        documents=[
            {
                "document_id": "chunk_project4_anomaly",
                "text": "ML-Pipeline-Anomaly-Detection anomaly context.",
                "metadata": build_metadata(source_project="project4"),
            }
        ],
        vectors=[deterministic_text_embedding(query, dimension=dimension)],
        dimension=dimension,
    )

    result = run_search_script(
        index_dir,
        query=query,
        top_k=5,
        filters="source_project=project1",
    )

    assert result.returncode == 0, result.stderr
    assert "results=0" in result.stdout
    assert parse_json_result_lines(result.stdout) == []


def test_search_vector_index_script_rejects_missing_index_files(tmp_path: Path) -> None:
    index_dir = tmp_path / "missing_vector_index"

    result = run_search_script(
        index_dir,
        query="show anomalies detected by ML pipeline",
        top_k=5,
    )

    assert result.returncode != 0
    assert "missing vector index file" in result.stderr


def test_search_vector_index_script_rejects_bad_filter_syntax(tmp_path: Path) -> None:
    index_dir = tmp_path / "vector_index"
    query = "show anomalies detected by ML pipeline"
    dimension = 64

    write_index(
        index_dir,
        documents=[
            {
                "document_id": "chunk_project4_anomaly",
                "text": "ML-Pipeline-Anomaly-Detection anomaly context.",
                "metadata": build_metadata(source_project="project4"),
            }
        ],
        vectors=[deterministic_text_embedding(query, dimension=dimension)],
        dimension=dimension,
    )

    result = run_search_script(
        index_dir,
        query=query,
        top_k=5,
        filters="source_project",
    )

    assert result.returncode != 0
    assert "filter must use field=value syntax" in result.stderr


def test_search_vector_index_supports_typed_metadata_filter_flags(tmp_path) -> None:
    import json
    import subprocess
    import sys

    import numpy as np

    index_dir = tmp_path / "vector_index"
    index_dir.mkdir()

    np.save(
        index_dir / "vectors.npy",
        np.array(
            [
                [1.0, 0.0, 0.0],
                [0.9, 0.1, 0.0],
            ],
            dtype=float,
        ),
    )

    manifest = {
        "collection_name": "project5_local",
        "dimension": 3,
        "embedding_model_version": "local-v001",
        "files": {
            "vectors": "vectors.npy",
            "documents": "documents.jsonl",
        },
    }
    (index_dir / "manifest.json").write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )

    project4_metadata = {
        "source_project": "project4",
        "source_system": "project4_ml",
        "source_entity": "anomaly_predictions",
        "source_record_id": "prediction_001",
        "event_timestamp": "2026-06-17T08:30:00+00:00",
        "ingestion_timestamp": "2026-06-17T12:30:00+00:00",
        "schema_version": "feature_schema_v001",
        "source_document_hash": "a" * 64,
        "chunk_hash": "b" * 64,
        "embedding_model": "deterministic-hash-embedding",
        "embedding_model_version": "local-v001",
        "domain_tag": "ml_anomalies",
        "security_classification": "internal",
    }
    project1_metadata = {
        "source_project": "project1",
        "source_system": "local_file",
        "source_entity": "events_sample",
        "source_record_id": "evt_sample_001",
        "event_timestamp": "2026-06-17T08:30:00+00:00",
        "ingestion_timestamp": "2026-06-17T12:30:00+00:00",
        "schema_version": "source_schema_v001",
        "source_document_hash": "c" * 64,
        "chunk_hash": "d" * 64,
        "embedding_model": "deterministic-hash-embedding",
        "embedding_model_version": "local-v001",
        "domain_tag": "streaming_events",
        "security_classification": "internal",
    }
    documents = [
        {
            "document_id": "chunk_project4_anomaly",
            "text": "ML-Pipeline-Anomaly-Detection anomaly prediction evidence.",
            "metadata": project4_metadata,
        },
        {
            "document_id": "chunk_project1_event",
            "text": "Real-time-personalization-pipeline streaming event evidence.",
            "metadata": project1_metadata,
        },
    ]

    with (index_dir / "documents.jsonl").open("w", encoding="utf-8") as file:
        for document in documents:
            file.write(json.dumps(document, sort_keys=True) + "\n")

    result = subprocess.run(
        [
            sys.executable,
            "scripts/search_vector_index.py",
            "--index-dir",
            str(index_dir),
            "--query",
            "anomaly alerts",
            "--top-k",
            "5",
            "--source-project",
            "project4",
            "--source-system",
            "project4_ml",
            "--source-table",
            "anomaly_predictions",
            "--domain-tag",
            "ml_anomalies",
            "--event-timestamp-start",
            "2026-06-01T00:00:00+00:00",
            "--event-timestamp-end",
            "2026-06-30T00:00:00+00:00",
            "--schema-version",
            "feature_schema_v001",
            "--security-classification",
            "internal",
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert "results=1" in result.stdout

    records = [
        json.loads(line)
        for line in result.stdout.splitlines()
        if line.startswith("{")
    ]

    assert [record["document_id"] for record in records] == [
        "chunk_project4_anomaly"
    ]
    assert records[0]["metadata"]["source_project"] == "project4"
    assert records[0]["metadata"]["source_entity"] == "anomaly_predictions"

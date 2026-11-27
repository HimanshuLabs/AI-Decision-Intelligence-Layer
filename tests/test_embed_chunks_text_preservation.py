"""Tests that chunk text is preserved in embedding JSONL artifacts."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


def build_chunk_record(*, chunk_id: str, text: str) -> dict[str, object]:
    return {
        "chunk_id": chunk_id,
        "chunk_hash": "a" * 64,
        "chunk_index": 0,
        "chunk_count": 1,
        "text": text,
        "word_count": len(text.split()),
        "metadata": {
            "source_project": "project1",
            "source_system": "local_file",
            "source_entity": "events_sample",
            "source_record_id": "evt_sample_001",
            "event_timestamp": "2026-06-17T08:30:00+00:00",
            "ingestion_timestamp": "2026-06-17T12:29:11.540841+00:00",
            "schema_version": "source_schema_v001",
            "source_document_hash": "b" * 64,
            "domain_tag": "streaming_events",
            "pipeline_run_id": "local_project1_adapter",
        },
    }


def write_jsonl(path: Path, records: list[dict[str, object]]) -> None:
    path.write_text(
        "".join(f"{json.dumps(record, sort_keys=True)}\n" for record in records),
        encoding="utf-8",
    )


def test_embed_chunks_script_preserves_chunk_text_in_embedding_records(
    tmp_path: Path,
) -> None:
    input_path = tmp_path / "chunks.jsonl"
    output_path = tmp_path / "embeddings.jsonl"

    chunk_text = (
        "Real-time-personalization-pipeline captured a normal product view streaming event."
    )

    write_jsonl(
        input_path,
        [
            build_chunk_record(
                chunk_id="chunk_ragdoc_project1_events_sample_evt_sample_001_0000",
                text=chunk_text,
            )
        ],
    )

    result = subprocess.run(
        [
            sys.executable,
            "scripts/embed_chunks.py",
            "--input",
            str(input_path),
            "--output",
            str(output_path),
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert "embedded_chunks=1" in result.stdout

    records = [
        json.loads(line)
        for line in output_path.read_text(encoding="utf-8").splitlines()
    ]

    assert len(records) == 1

    record = records[0]
    assert record["input_id"] == "chunk_ragdoc_project1_events_sample_evt_sample_001_0000"
    assert record["text"] == chunk_text
    assert record["text_hash"]
    assert record["metadata"]["chunk_hash"] == "a" * 64
    assert record["metadata"]["embedding_provider"] == "deterministic"
    assert record["metadata"]["embedding_model"] == "deterministic-hash-embedding"
    assert record["metadata"]["embedding_model_version"] == "local-v001"

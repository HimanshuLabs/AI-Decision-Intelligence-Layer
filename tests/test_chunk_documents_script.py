"""Tests for the chunk_documents CLI script."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


def write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def build_document_payload(text: str) -> dict[str, object]:
    return {
        "content_hash": "1a04c5dcdd60e900da199645e43157d9f2fb764053e96e25ad52e5afbf0fc509",
        "document_id": "ragdoc_project1_events_sample_evt_sample_001",
        "generated_at": "2026-06-17T13:05:46.221833+00:00",
        "metadata": {
            "domain_tag": "streaming_events",
            "embedding_model": "not_embedded",
            "embedding_model_version": "not_embedded",
            "event_timestamp": "2026-06-17T08:30:00+00:00",
            "extra": {"source_text": "sample"},
            "ingestion_timestamp": "2026-06-17T12:29:11.540841+00:00",
            "pipeline_run_id": "local_project1_adapter",
            "schema_version": "source_schema_v001",
            "source_document_hash": (
                "24cf5dfc6f45ebdbf678d5f6aa5de390b5e162f36e374eb1534eeb3aff492546"
            ),
            "source_entity": "events_sample",
            "source_id": "project1.files.events_sample",
            "source_project": "project1",
            "source_record_id": "evt_sample_001",
            "source_system": "local_file",
        },
        "status": "generated",
        "text": text,
    }


def test_chunk_documents_script_writes_chunk_jsonl(tmp_path: Path) -> None:
    input_path = tmp_path / "documents_validated.jsonl"
    output_path = tmp_path / "chunks.jsonl"

    write_jsonl(
        input_path,
        [
            build_document_payload(
                text="one two three four five six seven eight nine ten eleven twelve",
            ),
        ],
    )

    result = subprocess.run(
        [
            sys.executable,
            "scripts/chunk_documents.py",
            "--input",
            str(input_path),
            "--output",
            str(output_path),
            "--chunk-size-words",
            "5",
            "--chunk-overlap-words",
            "2",
            "--security-classification",
            "internal",
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    rows = [
        json.loads(line)
        for line in output_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    assert "Chunking complete: documents=1, chunks=4" in result.stdout
    assert len(rows) == 4
    assert rows[0]["chunk_id"] == "chunk_ragdoc_project1_events_sample_evt_sample_001_0000"
    assert rows[0]["text"] == "one two three four five"
    assert rows[1]["text"] == "four five six seven eight"
    assert rows[0]["metadata"]["source_project"] == "project1"
    assert rows[0]["metadata"]["source_record_id"] == "evt_sample_001"
    assert rows[0]["metadata"]["security_classification"] == "internal"
    assert len(rows[0]["chunk_hash"]) == 64


def test_chunk_documents_script_fails_for_missing_input(tmp_path: Path) -> None:
    output_path = tmp_path / "chunks.jsonl"

    result = subprocess.run(
        [
            sys.executable,
            "scripts/chunk_documents.py",
            "--input",
            str(tmp_path / "missing.jsonl"),
            "--output",
            str(output_path),
        ],
        capture_output=True,
        text=True,
    )

    assert result.returncode != 0
    assert "Input file does not exist" in result.stderr

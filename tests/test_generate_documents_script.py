"""Tests for the RAG document generation CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from scripts.generate_documents import generate_documents_file, main, read_jsonl


def build_source_record(**overrides) -> dict[str, object]:
    values: dict[str, object] = {
        "source_id": "project1.files.events_sample",
        "source_project": "project1",
        "source_system": "local_file",
        "source_entity": "events_sample",
        "source_record_id": "evt_sample_001",
        "domain_tag": "streaming_events",
        "schema_version": "source_schema_v001",
        "document_hash": "a" * 64,
        "event_timestamp": "2026-06-17T08:30:00+00:00",
        "ingestion_timestamp": "2026-06-17T12:30:00+00:00",
        "pipeline_run_id": "local_project1_adapter",
        "text": "raw extracted text",
        "payload": {
            "user_id": "user_001",
            "product_id": "sku_001",
            "event_type": "product_view",
        },
    }
    values.update(overrides)
    return values


def write_source_jsonl(path: Path, records: list[dict[str, object]]) -> None:
    path.write_text(
        "".join(
            f"{json.dumps(record, sort_keys=True)}\n"
            for record in records
        ),
        encoding="utf-8",
    )


def test_read_jsonl_reads_objects_and_skips_blank_lines(tmp_path: Path) -> None:
    input_path = tmp_path / "source_extracts.jsonl"
    input_path.write_text(
        "\n"
        f"{json.dumps(build_source_record(source_record_id='evt_sample_001'))}\n"
        "\n"
        f"{json.dumps(build_source_record(source_record_id='evt_sample_002'))}\n",
        encoding="utf-8",
    )

    records = list(read_jsonl(input_path))

    assert [record["source_record_id"] for record in records] == [
        "evt_sample_001",
        "evt_sample_002",
    ]


def test_read_jsonl_rejects_invalid_json(tmp_path: Path) -> None:
    input_path = tmp_path / "broken.jsonl"
    input_path.write_text('{"source_id": "missing-end"\n', encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid JSON on line 1"):
        list(read_jsonl(input_path))


def test_read_jsonl_rejects_non_object_json(tmp_path: Path) -> None:
    input_path = tmp_path / "array.jsonl"
    input_path.write_text('["not", "an", "object"]\n', encoding="utf-8")

    with pytest.raises(ValueError, match="Expected JSON object on line 1"):
        list(read_jsonl(input_path))


def test_generate_documents_file_writes_rag_documents_jsonl(tmp_path: Path) -> None:
    input_path = tmp_path / "source_extracts.jsonl"
    output_path = tmp_path / "nested" / "documents.jsonl"

    write_source_jsonl(
        input_path,
        [
            build_source_record(source_record_id="evt_sample_001"),
            build_source_record(source_record_id="evt_sample_002"),
        ],
    )

    document_count = generate_documents_file(input_path, output_path)

    assert document_count == 2
    assert output_path.exists()

    documents = [
        json.loads(line)
        for line in output_path.read_text(encoding="utf-8").splitlines()
    ]

    assert [document["document_id"] for document in documents] == [
        "ragdoc_project1_events_sample_evt_sample_001",
        "ragdoc_project1_events_sample_evt_sample_002",
    ]
    assert documents[0]["status"] == "generated"
    assert documents[0]["metadata"]["source_project"] == "project1"
    assert documents[0]["metadata"]["embedding_model"] == "not_embedded"
    assert documents[0]["metadata"]["embedding_model_version"] == "not_embedded"
    assert documents[0]["text"].startswith("Real-time-personalization-pipeline streaming event "
        "record")


def test_main_generates_documents_and_prints_summary(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    input_path = tmp_path / "source_extracts.jsonl"
    output_path = tmp_path / "documents.jsonl"

    write_source_jsonl(input_path, [build_source_record()])

    exit_code = main(
        [
            "--input",
            str(input_path),
            "--output",
            str(output_path),
        ],
    )

    captured = capsys.readouterr()

    assert exit_code == 0
    assert "Generated 1 RAG documents." in captured.out
    assert f"Input: {input_path}" in captured.out
    assert f"Output: {output_path}" in captured.out
    assert output_path.exists()

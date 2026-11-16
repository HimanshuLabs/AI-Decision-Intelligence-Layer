"""Tests that content hashes cover stable content only.

An unchanged source record must produce the same document hash and the same
chunk hashes on every run, a real change must produce different ones, and the
document writer and validator must share one hashing function.
"""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

import project5_ai.chunking.models as chunk_models
import project5_ai.documents.models as document_models
from project5_ai.chunking.chunker import chunk_document
from project5_ai.documents.generator import generate_rag_document
from project5_ai.documents.hashing import (
    PER_RUN_EXTRA_FIELDS,
    PER_RUN_METADATA_FIELDS,
    canonical_chunk_hash_payload,
    canonical_document_hash_payload,
    compute_chunk_hash,
    compute_document_content_hash,
)
from project5_ai.documents.validation import validate_generated_document
from project5_ai.sources.base import ExtractedSourceRecord

REPO_ROOT = Path(__file__).resolve().parents[1]
FIRST_RUN = datetime(2026, 11, 16, 9, 0, tzinfo=UTC)
SECOND_RUN = FIRST_RUN + timedelta(hours=6)
NON_ASCII_TEXT = "Café order für Zoë: 価格 ¥1200 → naïve résumé ✓"


def extract_record(
    *,
    ingestion_timestamp: datetime = FIRST_RUN,
    pipeline_run_id: str = "run_a",
    **overrides: Any,
) -> ExtractedSourceRecord:
    fields: dict[str, Any] = {
        "source_id": "project2.files.orders",
        "source_project": "project2",
        "source_system": "local_file",
        "source_entity": "orders",
        "source_record_id": "order_001",
        "domain_tag": "marketing",
        "schema_version": "source_schema_v001",
        "payload": {"order_id": "order_001", "amount": 120},
        "text": "Order order_001 was placed for 120.",
        "event_timestamp": datetime(2026, 11, 15, 8, 30, tzinfo=UTC),
    }
    fields.update(overrides)
    return ExtractedSourceRecord(
        ingestion_timestamp=ingestion_timestamp,
        pipeline_run_id=pipeline_run_id,
        **fields,
    )


def record_mapping(record: ExtractedSourceRecord) -> dict[str, Any]:
    return {**record.to_source_metadata(), "text": record.text, "payload": dict(record.payload)}


def build_document_and_chunks(
    record: ExtractedSourceRecord,
    *,
    generated_at: datetime = FIRST_RUN,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    document = generate_rag_document(record_mapping(record)).to_dict()
    document["generated_at"] = generated_at.isoformat()
    return document, [chunk.to_dict() for chunk in chunk_document(document)]


def test_same_record_extracted_at_two_times_gives_equal_hashes() -> None:
    first_document, first_chunks = build_document_and_chunks(extract_record())
    second_document, second_chunks = build_document_and_chunks(
        extract_record(ingestion_timestamp=SECOND_RUN, pipeline_run_id="run_b"),
        generated_at=SECOND_RUN,
    )

    assert first_document["metadata"]["ingestion_timestamp"] == FIRST_RUN.isoformat()
    assert second_document["metadata"]["ingestion_timestamp"] == SECOND_RUN.isoformat()
    assert first_document["metadata"]["pipeline_run_id"] == "run_a"
    assert second_document["metadata"]["pipeline_run_id"] == "run_b"
    assert first_chunks[0]["metadata"]["extra"]["generated_at"] == FIRST_RUN.isoformat()
    assert second_chunks[0]["metadata"]["extra"]["generated_at"] == SECOND_RUN.isoformat()

    assert first_document["content_hash"] == second_document["content_hash"]
    assert first_chunks
    assert [chunk["chunk_hash"] for chunk in first_chunks] == [
        chunk["chunk_hash"] for chunk in second_chunks
    ]
    assert [chunk["metadata"]["parent_document_hash"] for chunk in first_chunks] == [
        chunk["metadata"]["parent_document_hash"] for chunk in second_chunks
    ]


@pytest.mark.parametrize(
    "changed_fields",
    (
        pytest.param({"text": "Order order_001 was placed for 125."}, id="text"),
        pytest.param({"payload": {"order_id": "order_001", "amount": 125}}, id="payload-value"),
        pytest.param({"schema_version": "source_schema_v002"}, id="schema-version"),
    ),
)
def test_a_real_source_change_gives_different_hashes(changed_fields: dict[str, Any]) -> None:
    original = extract_record()
    changed = extract_record(
        ingestion_timestamp=SECOND_RUN,
        pipeline_run_id="run_b",
        **changed_fields,
    )
    original_document, original_chunks = build_document_and_chunks(original)
    changed_document, changed_chunks = build_document_and_chunks(changed)

    assert original.document_hash != changed.document_hash
    assert original_document["content_hash"] != changed_document["content_hash"]
    assert original_chunks[0]["chunk_hash"] != changed_chunks[0]["chunk_hash"]
    assert (
        original_chunks[0]["metadata"]["source_document_hash"]
        != changed_chunks[0]["metadata"]["source_document_hash"]
    )


def test_an_embedding_model_version_change_gives_different_hashes() -> None:
    document, chunks = build_document_and_chunks(extract_record())
    changed_document = copy.deepcopy(document)
    changed_document["metadata"]["embedding_model_version"] = "v002"
    changed_chunk = copy.deepcopy(chunks[0])
    changed_chunk["metadata"]["embedding_model_version"] = "v002"

    assert compute_document_content_hash(changed_document) != document["content_hash"]
    assert compute_chunk_hash(changed_chunk) != chunks[0]["chunk_hash"]


@pytest.mark.parametrize(
    ("path", "value"),
    (
        pytest.param(("metadata", "ingestion_timestamp"), SECOND_RUN.isoformat(), id="ingested"),
        pytest.param(("metadata", "pipeline_run_id"), "another_run", id="run-id"),
        pytest.param(("generated_at",), SECOND_RUN.isoformat(), id="generated-at"),
    ),
)
def test_document_hash_ignores_per_run_fields(path: tuple[str, ...], value: str) -> None:
    document, _chunks = build_document_and_chunks(extract_record())
    changed = copy.deepcopy(document)
    target = changed
    for key in path[:-1]:
        target = target[key]
    assert target[path[-1]] != value
    target[path[-1]] = value

    assert compute_document_content_hash(changed) == document["content_hash"]


@pytest.mark.parametrize(
    ("path", "value"),
    (
        pytest.param(("metadata", "ingestion_timestamp"), SECOND_RUN.isoformat(), id="ingested"),
        pytest.param(("metadata", "pipeline_run_id"), "another_run", id="run-id"),
        pytest.param(
            ("metadata", "extra", "generated_at"), SECOND_RUN.isoformat(), id="generated-at"
        ),
        pytest.param(("created_at",), SECOND_RUN.isoformat(), id="created-at"),
    ),
)
def test_chunk_hash_ignores_per_run_fields(path: tuple[str, ...], value: str) -> None:
    _document, chunks = build_document_and_chunks(extract_record())
    changed = copy.deepcopy(chunks[0])
    target = changed
    for key in path[:-1]:
        target = target[key]
    assert target[path[-1]] != value
    target[path[-1]] = value

    assert compute_chunk_hash(changed) == chunks[0]["chunk_hash"]


def test_per_run_fields_are_stored_as_metadata_but_left_out_of_the_hash_input() -> None:
    document, chunks = build_document_and_chunks(extract_record())
    document_input = canonical_document_hash_payload(document)
    chunk_input = canonical_chunk_hash_payload(chunks[0])

    assert PER_RUN_METADATA_FIELDS == ("ingestion_timestamp", "pipeline_run_id")
    assert PER_RUN_EXTRA_FIELDS == ("generated_at",)
    for field_name in PER_RUN_METADATA_FIELDS:
        assert field_name in document["metadata"]
        assert field_name in chunks[0]["metadata"]
        assert field_name not in document_input["metadata"]
        assert field_name not in chunk_input["metadata"]
    assert "generated_at" in chunks[0]["metadata"]["extra"]
    assert "generated_at" not in chunk_input["metadata"]["extra"]
    assert "document_status" in chunk_input["metadata"]["extra"]
    assert set(document_input) == {"document_id", "text", "metadata", "status"}
    assert set(chunk_input) == {"chunk_id", "text", "word_count", "metadata"}


@pytest.mark.parametrize("ensure_ascii", (True, False))
def test_non_ascii_document_and_chunks_validate_after_a_json_round_trip(
    ensure_ascii: bool,
) -> None:
    record = extract_record(text=NON_ASCII_TEXT, payload={"note": NON_ASCII_TEXT})
    document, chunks = build_document_and_chunks(record)

    restored_document = json.loads(json.dumps(document, ensure_ascii=ensure_ascii))
    restored_chunk = json.loads(json.dumps(chunks[0], ensure_ascii=ensure_ascii))

    assert "価格" in restored_document["text"]
    assert compute_document_content_hash(restored_document) == document["content_hash"]
    assert validate_generated_document(restored_document).is_valid
    assert compute_chunk_hash(restored_chunk) == chunks[0]["chunk_hash"]


def test_writer_and_validator_share_one_hash_function() -> None:
    document = generate_rag_document(record_mapping(extract_record(text=NON_ASCII_TEXT)))
    chunk = chunk_document(document.to_dict())[0]

    assert document.content_hash == compute_document_content_hash(document.to_dict())
    assert chunk.chunk_hash == compute_chunk_hash(chunk.to_dict())
    assert document_models.compute_document_content_hash is compute_document_content_hash
    assert chunk_models.compute_chunk_hash is compute_chunk_hash


def run_script(script_name: str, *arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, f"scripts/{script_name}", *arguments],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )


def run_stages(work_dir: Path, *, sources_path: Path | None = None) -> str:
    """Run generate, validate, chunk, and index on one extract. Return the index output."""
    extract_path = sources_path or work_dir / "source_extracts.jsonl"
    stages: list[tuple[str, ...]] = []
    if sources_path is None:
        stages.append(
            (
                "extract_sources.py",
                "--mode",
                "sample",
                "--repo-root",
                str(REPO_ROOT),
                "--output",
                str(extract_path),
                "--summary-output",
                str(work_dir / "source_extract_summary.json"),
            )
        )
    stages += [
        (
            "generate_documents.py",
            "--input",
            str(extract_path),
            "--output",
            str(work_dir / "documents.jsonl"),
        ),
        (
            "validate_documents.py",
            "--input",
            str(work_dir / "documents.jsonl"),
            "--output",
            str(work_dir / "documents_validated.jsonl"),
        ),
        (
            "chunk_documents.py",
            "--input",
            str(work_dir / "documents_validated.jsonl"),
            "--output",
            str(work_dir / "chunks.jsonl"),
        ),
        (
            "incremental_index.py",
            "--chunks",
            str(work_dir / "chunks.jsonl"),
            "--index-dir",
            str(work_dir / "vector_index"),
            "--state-dir",
            str(work_dir / "state"),
        ),
    ]

    output = ""
    for script_name, *arguments in stages:
        result = run_script(script_name, *arguments)
        assert result.returncode == 0, f"{script_name} failed: {result.stdout}{result.stderr}"
        output = result.stdout
    return output


def test_second_pipeline_run_on_unchanged_sources_upserts_nothing(tmp_path: Path) -> None:
    first_output = run_stages(tmp_path)
    first_ingestion = json.loads(
        (tmp_path / "source_extracts.jsonl").read_text(encoding="utf-8").splitlines()[0]
    )["ingestion_timestamp"]

    second_output = run_stages(tmp_path)
    second_ingestion = json.loads(
        (tmp_path / "source_extracts.jsonl").read_text(encoding="utf-8").splitlines()[0]
    )["ingestion_timestamp"]

    assert first_ingestion != second_ingestion
    assert "requested=2 upserted=2 skipped=0" in first_output
    assert "requested=2 upserted=0 skipped=2" in second_output


def test_pipeline_stages_accept_non_ascii_text_and_reindex_a_real_change(
    tmp_path: Path,
) -> None:
    sources_path = tmp_path / "source_extracts.jsonl"

    def write_extract(record: ExtractedSourceRecord) -> None:
        sources_path.write_text(
            json.dumps(record_mapping(record), ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    write_extract(extract_record(text=NON_ASCII_TEXT))
    assert "requested=1 upserted=1 skipped=0" in run_stages(tmp_path, sources_path=sources_path)

    write_extract(
        extract_record(text=NON_ASCII_TEXT, ingestion_timestamp=SECOND_RUN, pipeline_run_id="run_b")
    )
    assert "requested=1 upserted=0 skipped=1" in run_stages(tmp_path, sources_path=sources_path)

    write_extract(
        extract_record(
            text=NON_ASCII_TEXT,
            payload={"order_id": "order_001", "amount": 125},
            ingestion_timestamp=SECOND_RUN,
            pipeline_run_id="run_b",
        )
    )
    assert "requested=1 upserted=1 skipped=0" in run_stages(tmp_path, sources_path=sources_path)

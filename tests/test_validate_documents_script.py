"""Tests for the generated document validation CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from project5_ai.documents.hashing import compute_document_content_hash


def build_payload(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "document_id": "ragdoc_project1_events_sample_evt_sample_001",
        "generated_at": "2026-06-17T13:05:46.221833+00:00",
        "metadata": {
            "domain_tag": "streaming_events",
            "embedding_model": "not_embedded",
            "embedding_model_version": "not_embedded",
            "event_timestamp": "2026-06-17T08:30:00+00:00",
            "extra": {
                "source_text": (
                    "User user_001 viewed product sku_001 in the "
                    "Real-time-personalization-pipeline "
                    "streaming event sample."
                )
            },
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
        "text": (
            "Real-time-personalization-pipeline streaming event record evt_sample_001 from "
            "events_sample. "
            "Domain tag: streaming_events. Event timestamp: "
            "2026-06-17T08:30:00+00:00. User user_001 performed event "
            "product_view for product sku_001."
        ),
    }

    content_hash_override = overrides.pop("content_hash", None)
    payload.update(overrides)

    if content_hash_override is None:
        payload["content_hash"] = compute_document_content_hash(payload)
    else:
        payload["content_hash"] = content_hash_override

    return payload


def write_jsonl(path: Path, documents: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as file:
        for document in documents:
            file.write(json.dumps(document, sort_keys=True))
            file.write("\n")


def run_validator(input_path: Path, output_path: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            "scripts/validate_documents.py",
            "--input",
            str(input_path),
            "--output",
            str(output_path),
        ],
        check=False,
        capture_output=True,
        text=True,
    )


def test_validate_documents_script_writes_valid_documents(tmp_path: Path) -> None:
    input_path = tmp_path / "documents.jsonl"
    output_path = tmp_path / "documents_validated.jsonl"
    document = build_payload()
    write_jsonl(input_path, [document])

    result = run_validator(input_path, output_path)

    assert result.returncode == 0
    assert "Document validation passed." in result.stdout
    assert "Validated documents: 1" in result.stdout
    assert result.stderr == ""
    assert output_path.is_file()

    written_documents = [
        json.loads(line)
        for line in output_path.read_text(encoding="utf-8").splitlines()
    ]
    assert written_documents == [document]


def test_validate_documents_script_fails_for_invalid_document(tmp_path: Path) -> None:
    input_path = tmp_path / "documents.jsonl"
    output_path = tmp_path / "documents_validated.jsonl"
    document = build_payload(text="   ")
    write_jsonl(input_path, [document])

    result = run_validator(input_path, output_path)

    assert result.returncode == 1
    assert "Document validation failed." in result.stderr
    assert "code=empty_text" in result.stderr
    assert not output_path.exists()


def test_validate_documents_script_fails_for_invalid_json(tmp_path: Path) -> None:
    input_path = tmp_path / "documents.jsonl"
    output_path = tmp_path / "documents_validated.jsonl"
    input_path.write_text("{not-json}\n", encoding="utf-8")

    result = run_validator(input_path, output_path)

    assert result.returncode == 1
    assert "invalid JSON" in result.stderr
    assert not output_path.exists()


def test_validate_documents_script_fails_for_missing_input_file(tmp_path: Path) -> None:
    input_path = tmp_path / "missing.jsonl"
    output_path = tmp_path / "documents_validated.jsonl"

    result = run_validator(input_path, output_path)

    assert result.returncode == 1
    assert "input file does not exist" in result.stderr
    assert not output_path.exists()

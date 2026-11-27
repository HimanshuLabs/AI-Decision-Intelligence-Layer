"""Tests for the local source extraction runner script."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType

from project5_ai.sources.base import (
    ExtractionStatus,
    skipped_extraction,
    successful_extraction,
)
from project5_ai.sources.file_adapter import JsonlFileSourceAdapter


def load_extract_sources_module() -> ModuleType:
    """Load scripts/extract_sources.py as an importable module."""
    script_path = Path("scripts/extract_sources.py")
    spec = importlib.util.spec_from_file_location("extract_sources", script_path)
    assert spec is not None
    assert spec.loader is not None

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_sample_adapter() -> JsonlFileSourceAdapter:
    """Build a sample adapter against the committed Real-time-personalization-pipeline fixture."""
    return JsonlFileSourceAdapter(
        source_id="project1.files.events_sample",
        path=Path("data/sample/project1_events_sample.jsonl"),
        source_project="project1",
        source_system="local_file",
        source_entity="events_sample",
        domain_tag="streaming_events",
        schema_version="source_schema_v001",
        pipeline_run_id="test_extract_sources",
    )


def test_extracted_record_to_dict_preserves_rag_lineage_fields() -> None:
    module = load_extract_sources_module()
    result = build_sample_adapter().extract()
    record = result.records[0]

    payload = module.extracted_record_to_dict(record)

    assert payload["source_id"] == "project1.files.events_sample"
    assert payload["source_project"] == "project1"
    assert payload["source_system"] == "local_file"
    assert payload["source_entity"] == "events_sample"
    assert payload["source_record_id"] == "evt_sample_001"
    assert payload["domain_tag"] == "streaming_events"
    assert payload["schema_version"] == "source_schema_v001"
    assert payload["document_hash"] == record.document_hash
    assert payload["event_timestamp"] == "2026-06-17T08:30:00+00:00"
    assert payload["text"].startswith("User user_001 viewed product sku_001")
    assert payload["payload"]["event_type"] == "product_view"


def test_collect_successful_records_ignores_skipped_results() -> None:
    module = load_extract_sources_module()
    success = build_sample_adapter().extract()
    skipped = skipped_extraction(
        source_id="project4.postgres.project4_ml",
        message="PostgreSQL source is unavailable.",
    )

    records = module.collect_successful_records((success, skipped))

    assert len(records) == 2
    assert {record.source_record_id for record in records} == {
        "evt_sample_001",
        "evt_sample_002",
    }


def test_build_summary_payload_counts_result_statuses(tmp_path: Path) -> None:
    module = load_extract_sources_module()
    success = build_sample_adapter().extract()
    skipped = skipped_extraction(
        source_id="project2_project3.postgres.marketing_analytics",
        message="PostgreSQL source is unavailable.",
    )

    summary = module.build_summary_payload(
        mode="sample",
        results=(success, skipped),
        output_path=tmp_path / "records.jsonl",
    )

    assert summary["mode"] == "sample"
    assert summary["source_count"] == 2
    assert summary["successful_source_count"] == 1
    assert summary["skipped_source_count"] == 1
    assert summary["failed_source_count"] == 0
    assert summary["record_count"] == 2
    assert len(summary["results"]) == 2


def test_write_records_jsonl_writes_one_line_per_record(tmp_path: Path) -> None:
    module = load_extract_sources_module()
    result = build_sample_adapter().extract()
    output_path = tmp_path / "records.jsonl"

    module.write_records_jsonl(result.records, output_path)

    lines = output_path.read_text(encoding="utf-8").splitlines()

    assert len(lines) == 2
    payload = json.loads(lines[0])
    assert payload["source_record_id"] == "evt_sample_001"
    assert payload["document_hash"] == result.records[0].document_hash


def test_main_sample_mode_writes_records_and_summary(tmp_path: Path) -> None:
    module = load_extract_sources_module()
    output_path = tmp_path / "source_extracts.jsonl"
    summary_path = tmp_path / "source_extract_summary.json"

    exit_code = module.main(
        [
            "--mode",
            "sample",
            "--output",
            str(output_path),
            "--summary-output",
            str(summary_path),
        ]
    )

    lines = output_path.read_text(encoding="utf-8").splitlines()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    assert exit_code == 0
    assert len(lines) == 2
    assert summary["mode"] == "sample"
    assert summary["source_count"] == 1
    assert summary["record_count"] == 2
    assert summary["skipped_source_count"] == 0
    assert summary["failed_source_count"] == 0


def test_extraction_result_to_dict_preserves_status() -> None:
    module = load_extract_sources_module()
    result = successful_extraction(
        source_id="project5.test.source",
        records=(),
        message="No records for this test.",
    )

    payload = module.extraction_result_to_dict(result)

    assert payload == {
        "source_id": "project5.test.source",
        "status": ExtractionStatus.SUCCESS.value,
        "message": "No records for this test.",
        "record_count": 0,
        "is_successful": True,
        "is_usable_for_indexing": True,
        "error_type": None,
        "slice_limit": None,
        "truncated": False,
    }

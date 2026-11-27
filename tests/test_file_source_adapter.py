"""Tests for local file source extraction adapters."""

from __future__ import annotations

import json
from pathlib import Path

from project5_ai.sources.base import ExtractionStatus
from project5_ai.sources.file_adapter import JsonlFileSourceAdapter
from project5_ai.sources.probes import ProbeStatus


def build_adapter(source_path: Path, **overrides) -> JsonlFileSourceAdapter:
    values = {
        "source_id": "project1.files.events_sample",
        "path": source_path,
        "source_project": "project1",
        "source_system": "local_file",
        "source_entity": "events_sample",
        "domain_tag": "streaming_events",
        "schema_version": "source_schema_v001",
        "pipeline_run_id": "local_test_run",
    }
    values.update(overrides)
    return JsonlFileSourceAdapter(**values)


def write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text(
        "".join(f"{json.dumps(row, sort_keys=True)}\n" for row in rows),
        encoding="utf-8",
    )


def test_jsonl_file_adapter_probe_reports_missing_file(tmp_path: Path) -> None:
    source_path = tmp_path / "missing_events.jsonl"
    adapter = build_adapter(source_path)

    result = adapter.probe()

    assert result.status is ProbeStatus.UNAVAILABLE
    assert result.is_usable_for_ingestion is False
    assert result.checked_value == str(source_path)
    assert result.message == "Local path does not exist."


def test_jsonl_file_adapter_extract_skips_missing_file(tmp_path: Path) -> None:
    source_path = tmp_path / "missing_events.jsonl"
    adapter = build_adapter(source_path)

    result = adapter.extract()

    assert result.status is ExtractionStatus.SKIPPED
    assert result.is_successful is False
    assert result.is_usable_for_indexing is False
    assert result.record_count == 0
    assert result.source_id == "project1.files.events_sample"
    assert result.message == (
        "JSONL source file is not available for extraction: "
        "Local path does not exist."
    )


def test_jsonl_file_adapter_extracts_valid_records(tmp_path: Path) -> None:
    source_path = tmp_path / "events.jsonl"
    write_jsonl(
        source_path,
        [
            {
                "source_record_id": "evt_001",
                "event_timestamp": "2026-06-17T08:30:00+00:00",
                "user_id": "user_001",
                "event_type": "product_view",
                "text": "User user_001 viewed product sku_001.",
            },
            {
                "source_record_id": "evt_002",
                "event_timestamp": "2026-06-17T08:31:00Z",
                "user_id": "user_002",
                "event_type": "add_to_cart",
                "text": "User user_002 added product sku_009 to cart.",
            },
        ],
    )
    adapter = build_adapter(source_path)

    result = adapter.extract()

    assert result.status is ExtractionStatus.SUCCESS
    assert result.is_successful is True
    assert result.is_usable_for_indexing is True
    assert result.message == "JSONL extraction completed."
    assert result.record_count == 2

    first = result.records[0]
    assert first.source_id == "project1.files.events_sample"
    assert first.source_project == "project1"
    assert first.source_system == "local_file"
    assert first.source_entity == "events_sample"
    assert first.source_record_id == "evt_001"
    assert first.domain_tag == "streaming_events"
    assert first.schema_version == "source_schema_v001"
    assert first.pipeline_run_id == "local_test_run"
    assert first.text == "User user_001 viewed product sku_001."
    assert first.event_timestamp is not None
    assert first.event_timestamp.isoformat() == "2026-06-17T08:30:00+00:00"
    assert first.extraction_metadata["adapter"] == "jsonl_file"
    assert first.extraction_metadata["line_number"] == 1

    second = result.records[1]
    assert second.source_record_id == "evt_002"
    assert second.event_timestamp is not None
    assert second.event_timestamp.isoformat() == "2026-06-17T08:31:00+00:00"


def test_jsonl_file_adapter_ignores_blank_lines(tmp_path: Path) -> None:
    source_path = tmp_path / "events.jsonl"
    source_path.write_text(
        "\n"
        '{"source_record_id": "evt_001", "text": "First event."}\n'
        "\n"
        '{"source_record_id": "evt_002", "text": "Second event."}\n',
        encoding="utf-8",
    )
    adapter = build_adapter(source_path, event_timestamp_field=None)

    result = adapter.extract()

    assert result.status is ExtractionStatus.SUCCESS
    assert result.record_count == 2
    assert result.records[0].source_record_id == "evt_001"
    assert result.records[1].source_record_id == "evt_002"


def test_jsonl_file_adapter_respects_max_records(tmp_path: Path) -> None:
    source_path = tmp_path / "events.jsonl"
    write_jsonl(
        source_path,
        [
            {"source_record_id": "evt_001", "text": "First event."},
            {"source_record_id": "evt_002", "text": "Second event."},
        ],
    )
    adapter = build_adapter(
        source_path,
        event_timestamp_field=None,
        max_records=1,
    )

    result = adapter.extract()

    assert result.status is ExtractionStatus.SUCCESS
    assert result.record_count == 1
    assert result.records[0].source_record_id == "evt_001"


def test_jsonl_file_adapter_supports_custom_record_and_text_fields(
    tmp_path: Path,
) -> None:
    source_path = tmp_path / "features.jsonl"
    write_jsonl(
        source_path,
        [
            {
                "user_id": "user_001",
                "summary": "User user_001 has 12 personalization features.",
            }
        ],
    )
    adapter = build_adapter(
        source_path,
        source_entity="user_features_sample",
        record_id_field="user_id",
        text_field="summary",
        event_timestamp_field=None,
    )

    result = adapter.extract()

    assert result.status is ExtractionStatus.SUCCESS
    assert result.record_count == 1
    assert result.records[0].source_record_id == "user_001"
    assert result.records[0].text == "User user_001 has 12 personalization features."
    assert result.records[0].source_entity == "user_features_sample"


def test_jsonl_file_adapter_fails_on_malformed_json(tmp_path: Path) -> None:
    source_path = tmp_path / "events.jsonl"
    source_path.write_text('{"source_record_id": "evt_001", bad json\n', encoding="utf-8")
    adapter = build_adapter(source_path)

    result = adapter.extract()

    assert result.status is ExtractionStatus.FAILED
    assert result.is_successful is False
    assert result.is_usable_for_indexing is False
    assert result.record_count == 0
    assert result.message == "JSONL extraction failed."
    assert result.error_type == "JSONDecodeError"


def test_jsonl_file_adapter_fails_when_record_id_is_missing(tmp_path: Path) -> None:
    source_path = tmp_path / "events.jsonl"
    write_jsonl(source_path, [{"text": "Missing record ID."}])
    adapter = build_adapter(source_path, event_timestamp_field=None)

    result = adapter.extract()

    assert result.status is ExtractionStatus.FAILED
    assert result.error_type == "ValueError"


def test_jsonl_file_adapter_fails_when_text_is_missing(tmp_path: Path) -> None:
    source_path = tmp_path / "events.jsonl"
    write_jsonl(source_path, [{"source_record_id": "evt_001"}])
    adapter = build_adapter(source_path, event_timestamp_field=None)

    result = adapter.extract()

    assert result.status is ExtractionStatus.FAILED
    assert result.error_type == "ValueError"


def test_jsonl_file_adapter_fails_on_naive_event_timestamp(tmp_path: Path) -> None:
    source_path = tmp_path / "events.jsonl"
    write_jsonl(
        source_path,
        [
            {
                "source_record_id": "evt_001",
                "event_timestamp": "2026-06-17T08:30:00",
                "text": "Naive timestamp event.",
            }
        ],
    )
    adapter = build_adapter(source_path)

    result = adapter.extract()

    assert result.status is ExtractionStatus.FAILED
    assert result.error_type == "ValueError"


def test_jsonl_file_adapter_extracts_repo_sample_fixture() -> None:
    source_path = Path("data/sample/project1_events_sample.jsonl")
    adapter = build_adapter(source_path)

    result = adapter.extract()

    assert result.status is ExtractionStatus.SUCCESS
    assert result.record_count == 2
    assert result.records[0].source_record_id == "evt_sample_001"
    assert result.records[0].source_project == "project1"
    assert result.records[0].source_system == "local_file"
    assert result.records[0].source_entity == "events_sample"
    assert result.records[0].domain_tag == "streaming_events"
    assert result.records[0].schema_version == "source_schema_v001"
    assert result.records[0].text == (
        "User user_001 viewed product sku_001 in the Real-time-personalization-pipeline streaming "
        "event sample."
    )
    assert result.records[1].source_record_id == "evt_sample_002"

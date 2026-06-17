"""Run local source extraction for Project 5.

The runner writes extracted source records as JSONL for downstream RAG
document generation. It degrades gracefully when optional local Project
databases are not running.

Modes:
- sample: extract only committed repo-local sample data
- local: run all local Project 1-4 adapter shells
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from project5_ai.sources.base import ExtractedSourceRecord, ExtractionResult
from project5_ai.sources.project1_adapter import build_project1_source_adapters
from project5_ai.sources.project2_project3_adapter import (
    build_project2_project3_source_adapters,
)
from project5_ai.sources.project4_adapter import build_project4_source_adapters


def _json_default(value: Any) -> str:
    """Serialize non-JSON-native values for extraction output."""
    if isinstance(value, datetime):
        return value.isoformat()
    return str(value)


def extracted_record_to_dict(record: ExtractedSourceRecord) -> dict[str, Any]:
    """Serialize one extracted record for JSONL output."""
    return {
        "source_id": record.source_id,
        "source_project": record.source_project,
        "source_system": record.source_system,
        "source_entity": record.source_entity,
        "source_record_id": record.source_record_id,
        "domain_tag": record.domain_tag,
        "schema_version": record.schema_version,
        "document_hash": record.document_hash,
        "event_timestamp": (
            record.event_timestamp.isoformat()
            if record.event_timestamp is not None
            else None
        ),
        "ingestion_timestamp": record.ingestion_timestamp.isoformat(),
        "pipeline_run_id": record.pipeline_run_id,
        "text": record.text,
        "payload": dict(record.payload),
        "extraction_metadata": dict(record.extraction_metadata),
    }


def extraction_result_to_dict(result: ExtractionResult) -> dict[str, Any]:
    """Serialize one extraction result summary."""
    return {
        "source_id": result.source_id,
        "status": result.status.value,
        "message": result.message,
        "record_count": result.record_count,
        "is_successful": result.is_successful,
        "is_usable_for_indexing": result.is_usable_for_indexing,
        "error_type": result.error_type,
    }


def build_sample_extraction_results(repo_root: Path) -> tuple[ExtractionResult, ...]:
    """Build extraction results for committed sample data only."""
    project1_adapters = build_project1_source_adapters(repo_root=repo_root)
    return (project1_adapters.events_sample.extract(),)


def build_local_extraction_results(repo_root: Path) -> tuple[ExtractionResult, ...]:
    """Build extraction results for all local Project 1-4 adapter bundles."""
    results: list[ExtractionResult] = []

    results.extend(build_project1_source_adapters(repo_root=repo_root).extract_all())
    results.extend(build_project2_project3_source_adapters().extract_all())
    results.extend(build_project4_source_adapters().extract_all())

    return tuple(results)


def collect_successful_records(
    results: tuple[ExtractionResult, ...],
) -> tuple[ExtractedSourceRecord, ...]:
    """Collect records from successful extraction results only."""
    records: list[ExtractedSourceRecord] = []

    for result in results:
        if result.is_usable_for_indexing:
            records.extend(result.records)

    return tuple(records)


def build_summary_payload(
    *,
    mode: str,
    results: tuple[ExtractionResult, ...],
    output_path: Path,
) -> dict[str, Any]:
    """Build a summary payload for the extraction run."""
    records = collect_successful_records(results)
    successful_count = sum(result.is_successful for result in results)
    skipped_count = sum(result.status.value == "skipped" for result in results)
    failed_count = sum(result.status.value == "failed" for result in results)

    return {
        "mode": mode,
        "output_path": str(output_path),
        "source_count": len(results),
        "successful_source_count": successful_count,
        "skipped_source_count": skipped_count,
        "failed_source_count": failed_count,
        "record_count": len(records),
        "results": [extraction_result_to_dict(result) for result in results],
    }


def write_records_jsonl(
    records: tuple[ExtractedSourceRecord, ...],
    output_path: Path,
) -> None:
    """Write extracted records to JSONL."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(
                json.dumps(
                    extracted_record_to_dict(record),
                    default=_json_default,
                    sort_keys=True,
                )
            )
            file.write("\n")


def write_summary_json(summary: dict[str, Any], output_path: Path) -> None:
    """Write extraction summary JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def build_argument_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    parser = argparse.ArgumentParser(
        description="Extract local Project 1-4 sources into JSONL records."
    )
    parser.add_argument(
        "--mode",
        choices=("sample", "local"),
        default="sample",
        help="Extraction mode to run.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Project 5 repository root.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="JSONL output path for extracted records.",
    )
    parser.add_argument(
        "--summary-output",
        type=Path,
        default=None,
        help="Optional JSON output path for extraction summary.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run source extraction."""
    parser = build_argument_parser()
    args = parser.parse_args(argv)

    repo_root = args.repo_root.expanduser().resolve()
    output_path = args.output.expanduser()

    if args.mode == "sample":
        results = build_sample_extraction_results(repo_root)
    else:
        results = build_local_extraction_results(repo_root)

    records = collect_successful_records(results)
    write_records_jsonl(records, output_path)

    summary = build_summary_payload(
        mode=args.mode,
        results=results,
        output_path=output_path,
    )

    if args.summary_output is not None:
        write_summary_json(summary, args.summary_output.expanduser())

    print(
        "Extraction completed: "
        f"mode={args.mode}, "
        f"sources={summary['source_count']}, "
        f"records={summary['record_count']}, "
        f"skipped={summary['skipped_source_count']}, "
        f"failed={summary['failed_source_count']}"
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

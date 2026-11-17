"""Run local source extraction for Project 5.

The runner writes extracted source records as JSONL for downstream RAG
document generation. It degrades gracefully when optional local Project
databases are not running.

Modes:
- sample: extract only committed repo-local sample data
- local: run all local Project 1-4 adapter shells
- project4: read the three Project 4 integration views through the read-only
  reader, and nothing else. A failed read exits non-zero and leaves the previous
  extract file untouched.
- project1: read the Project 1 user features through its HTTP API on
  127.0.0.1, and nothing else. A failed read exits non-zero and leaves the
  previous extract file untouched.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from project5_ai.atomic_files import atomic_write_bytes
from project5_ai.documents.generator import build_document_id
from project5_ai.serialization import json_default, scalar_to_text
from project5_ai.sources.base import (
    ExtractedSourceRecord,
    ExtractionResult,
    successful_extraction,
)
from project5_ai.sources.project1_adapter import build_project1_source_adapters
from project5_ai.sources.project1_features_reader import (
    PROJECT1_FEATURES_SOURCE_ID,
    Project1FeaturesReader,
    Project1FeaturesReaderError,
    build_project1_feature_records,
)
from project5_ai.sources.project2_project3_adapter import (
    build_project2_project3_source_adapters,
)
from project5_ai.sources.project4_adapter import (
    build_project4_source_adapters,
    default_project4_postgres_config,
)
from project5_ai.sources.project4_reader import (
    Project4ReaderError,
    Project4ViewReader,
    build_project4_source_records,
)
from project5_ai.sources.project4_views import PROJECT4_VIEWS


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
            scalar_to_text(record.event_timestamp)
            if record.event_timestamp is not None
            else None
        ),
        "ingestion_timestamp": scalar_to_text(record.ingestion_timestamp),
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


def build_project4_view_reader() -> Project4ViewReader:
    """Build the read-only reader for the Project 4 integration views."""
    return Project4ViewReader(config=default_project4_postgres_config())


def build_project4_extraction_results() -> tuple[ExtractionResult, ...]:
    """Read the three Project 4 views and nothing else.

    Either every view is read and converted, or an error is raised and no
    result is returned. Project 1 and Project 2 are never touched.
    """
    reads = build_project4_view_reader().read_all()
    results: list[ExtractionResult] = []
    document_ids: set[str] = set()

    for view in PROJECT4_VIEWS:
        read = reads[view.view_name]
        records = build_project4_source_records(view, read.rows)

        for record in records:
            document_id = build_document_id(record.to_source_metadata())
            if document_id in document_ids:
                raise Project4ReaderError(
                    f"Two Project 4 rows map to the same document id {document_id}."
                )
            document_ids.add(document_id)

        results.append(
            successful_extraction(
                view.source_id,
                records,
                message=(
                    f"Read {read.selected_row_count} of {read.total_row_count} rows "
                    f"from {view.qualified_name}."
                ),
            )
        )

    return tuple(results)


def build_project1_features_reader() -> Project1FeaturesReader:
    """Build the reader for the Project 1 feature API on the loopback address."""
    return Project1FeaturesReader()


def build_project1_extraction_results() -> tuple[ExtractionResult, ...]:
    """Read every user from the Project 1 feature API and nothing else.

    Either the whole walk is read and converted, or an error is raised and no
    result is returned. No database, no broker and no other project is touched.
    """
    read = build_project1_features_reader().read_all()
    records = build_project1_feature_records(read)
    document_ids = {build_document_id(record.to_source_metadata()) for record in records}

    if len(document_ids) != len(records):
        raise Project1FeaturesReaderError("Two Project 1 users map to the same document id.")

    return (
        successful_extraction(
            PROJECT1_FEATURES_SOURCE_ID,
            records,
            message=(
                f"Read {read.row_count} users in {read.page_count} pages from GET /features; "
                f"features_computed_at {scalar_to_text(read.features_computed_at)}."
            ),
        ),
    )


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

    lines = [
        json.dumps(
            extracted_record_to_dict(record),
            default=json_default,
            sort_keys=True,
        )
        + "\n"
        for record in records
    ]
    atomic_write_bytes(output_path, "".join(lines).encode("utf-8"))


def write_summary_json(summary: dict[str, Any], output_path: Path) -> None:
    """Write extraction summary JSON so that a reader never sees a partial file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_bytes(
        output_path,
        (json.dumps(summary, indent=2, sort_keys=True) + "\n").encode("utf-8"),
    )


def build_argument_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    parser = argparse.ArgumentParser(
        description="Extract local Project 1-4 sources into JSONL records."
    )
    parser.add_argument(
        "--mode",
        choices=("sample", "local", "project4", "project1"),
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
    elif args.mode == "project4":
        try:
            results = build_project4_extraction_results()
        except (Project4ReaderError, ValueError) as error:
            print(
                f"Project 4 extraction failed: {error} "
                "Nothing was written; the previous extract file is untouched.",
                file=sys.stderr,
            )
            return 1
    elif args.mode == "project1":
        try:
            results = build_project1_extraction_results()
        except (Project1FeaturesReaderError, ValueError) as error:
            print(
                f"Project 1 extraction failed: {error} "
                "Nothing was written; the previous extract file is untouched.",
                file=sys.stderr,
            )
            return 1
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

"""Run local source extraction for AI-Decision-Intelligence-Layer.

The runner writes extracted source records as JSONL for downstream RAG
document generation. It degrades gracefully when optional local Project
databases are not running.

Modes:
- sample: extract only committed repo-local sample data
- local: run all local upstream adapter shells
- project4: read the three ML-Pipeline-Anomaly-Detection integration views through the read-only
  reader, and nothing else. Predictions and drift rows are bounded slices. A
  failed read exits non-zero and leaves the previous extract file untouched.
- project1: read the first users, by ascending user_id, of the Real-time-personalization-pipeline
  feature API on 127.0.0.1, and nothing else. A failed read exits non-zero and leaves the
  previous extract file untouched.
- lakehouse: read the Batch-Lakehouse-Marketing-Analytics marts through the read-only reader,
  and nothing else: every campaign, product and day of revenue, a bounded slice of the
  customers without their personal columns, and the KPI summaries the fixed statements
  compute. A failed read exits non-zero and leaves the previous extract file untouched.

A bounded read says so. Every source of the summary carries record_count,
slice_limit and truncated, and the completion line ends with the number of
truncated sources. The ML-Pipeline-Anomaly-Detection predictions source also carries the batch run
it was read from (batch_run_id, null when the anomaly platform holds no batch run) and
selection_row_count, the anomalies of that run before the slice limit.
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
    BatchRunRead,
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
from project5_ai.sources.project2_marts import (
    KPI_SUMMARY_SOURCE_ID,
    LAKEHOUSE_ROW_MARTS,
)
from project5_ai.sources.project2_project3_adapter import (
    build_project2_project3_source_adapters,
    default_project2_project3_postgres_config,
)
from project5_ai.sources.project2_reader import (
    LakehouseMartReader,
    LakehouseReaderError,
    read_message,
)
from project5_ai.sources.project2_records import build_lakehouse_records
from project5_ai.sources.project4_adapter import (
    build_project4_source_adapters,
    default_project4_postgres_config,
)
from project5_ai.sources.project4_reader import (
    Project4ReaderError,
    Project4ViewRead,
    Project4ViewReader,
    build_project4_source_records,
)
from project5_ai.sources.project4_views import (
    DRIFT_VALIDATION_ROLLBACK_VIEW,
    PREDICTION_OUTPUTS_VIEW,
    PROJECT4_VIEWS,
    Project4ViewSpec,
)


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
        "slice_limit": result.slice_limit,
        "truncated": result.truncated,
        **(
            {
                "batch_run_id": result.batch_run.batch_run_id,
                "selection_row_count": result.batch_run.selection_row_count,
            }
            if result.batch_run is not None
            else {}
        ),
    }


def build_sample_extraction_results(repo_root: Path) -> tuple[ExtractionResult, ...]:
    """Build extraction results for committed sample data only."""
    project1_adapters = build_project1_source_adapters(repo_root=repo_root)
    return (project1_adapters.events_sample.extract(),)


def build_local_extraction_results(repo_root: Path) -> tuple[ExtractionResult, ...]:
    """Build extraction results for all local upstream adapter bundles."""
    results: list[ExtractionResult] = []

    results.extend(build_project1_source_adapters(repo_root=repo_root).extract_all())
    results.extend(build_project2_project3_source_adapters().extract_all())
    results.extend(build_project4_source_adapters().extract_all())

    return tuple(results)


def build_project4_view_reader() -> Project4ViewReader:
    """Build the read-only reader for the ML-Pipeline-Anomaly-Detection integration views."""
    return Project4ViewReader(config=default_project4_postgres_config())


def project4_read_message(view: Project4ViewSpec, read: Project4ViewRead) -> str:
    """Return the sentence that says what one view read took and what it left."""
    if view is PREDICTION_OUTPUTS_VIEW:
        run = read.batch_run
        if run is None or run.batch_run_id is None or run.recorded_at is None:
            return (
                f"ML-Pipeline-Anomaly-Detection holds no batch run: read 0 anomalies "
                f"from {view.qualified_name} "
                f"({read.total_row_count} rows in the view; online predictions are not "
                f"indexed); slice limit {read.slice_limit}, truncated "
                f"{str(read.truncated).lower()}."
            )
        return (
            f"Read {read.selected_row_count} of {read.selection_row_count} anomalies of "
            f"batch run {run.batch_run_id}, recorded_at {scalar_to_text(run.recorded_at)}, "
            f"the latest, from {view.qualified_name} ({read.total_row_count} rows in "
            f"the view); slice limit {read.slice_limit}, truncated "
            f"{str(read.truncated).lower()}."
        )
    if view is DRIFT_VALIDATION_ROLLBACK_VIEW:
        return (
            f"Read the newest {read.selected_row_count} of {read.total_row_count} rows "
            f"from {view.qualified_name}; slice limit {read.slice_limit}, truncated "
            f"{str(read.truncated).lower()}."
        )
    return (
        f"Read {read.selected_row_count} of {read.total_row_count} rows "
        f"from {view.qualified_name}."
    )


def build_project4_extraction_results() -> tuple[ExtractionResult, ...]:
    """Read the three ML-Pipeline-Anomaly-Detection views and nothing else.

    Either every view is read and converted, or an error is raised and no
    result is returned. The feature pipeline and Batch-Lakehouse-Marketing-Analytics are never
    touched.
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
                    f"Two ML-Pipeline-Anomaly-Detection rows map to the same document id "
                    f"{document_id}."
                )
            document_ids.add(document_id)

        results.append(
            successful_extraction(
                view.source_id,
                records,
                message=project4_read_message(view, read),
                truncated=read.truncated,
                slice_limit=read.slice_limit,
                batch_run=(
                    BatchRunRead(
                        batch_run_id=read.batch_run.batch_run_id,
                        selection_row_count=read.selection_row_count,
                    )
                    if read.batch_run is not None
                    else None
                ),
            )
        )

    return tuple(results)


def build_project1_features_reader() -> Project1FeaturesReader:
    """Build the reader for the Real-time-personalization-pipeline feature API on the loopback
    address."""
    return Project1FeaturesReader()


def build_project1_extraction_results() -> tuple[ExtractionResult, ...]:
    """Read the first users of the Real-time-personalization-pipeline feature API and nothing else.

    Either the whole slice is read and converted, or an error is raised and no
    result is returned. No database, no broker and no other project is touched.
    """
    read = build_project1_features_reader().read_slice()
    records = build_project1_feature_records(read)
    document_ids = {build_document_id(record.to_source_metadata()) for record in records}

    if len(document_ids) != len(records):
        raise Project1FeaturesReaderError(
            "Two Real-time-personalization-pipeline users map to the same document id."
        )

    return (
        successful_extraction(
            PROJECT1_FEATURES_SOURCE_ID,
            records,
            message=(
                f"Read {read.row_count} users in {read.page_count} pages from GET /features; "
                f"features_computed_at {scalar_to_text(read.features_computed_at)}; "
                f"slice limit {read.slice_limit}, truncated {str(read.truncated).lower()}."
            ),
            truncated=read.truncated,
            slice_limit=read.slice_limit,
        ),
    )


def build_lakehouse_mart_reader() -> LakehouseMartReader:
    """Build the read-only reader for the Batch-Lakehouse-Marketing-Analytics marts."""
    return LakehouseMartReader(config=default_project2_project3_postgres_config())


def build_lakehouse_extraction_results() -> tuple[ExtractionResult, ...]:
    """Read the Batch-Lakehouse-Marketing-Analytics marts and nothing else.

    Either every mart and every summary is read and converted, or an error is
    raised and no result is returned. The feature pipeline and the anomaly
    platform are never touched.
    """
    read = build_lakehouse_mart_reader().read_all()
    records_by_source = build_lakehouse_records(read)
    document_ids: set[str] = set()

    for records in records_by_source.values():
        for record in records:
            document_id = build_document_id(record.to_source_metadata())
            if document_id in document_ids:
                raise LakehouseReaderError(
                    f"Two Batch-Lakehouse-Marketing-Analytics records map to the same document "
                    f"id {document_id}."
                )
            document_ids.add(document_id)

    results: list[ExtractionResult] = []
    for mart in LAKEHOUSE_ROW_MARTS:
        mart_read = read.marts[mart.relation_name]
        results.append(
            successful_extraction(
                mart.source_id,
                records_by_source[mart.source_id],
                message=f"{read_message(mart, mart_read)} As of {read.as_of.isoformat()}.",
                truncated=mart_read.truncated,
                slice_limit=mart_read.slice_limit,
            )
        )
    summary_records = records_by_source[KPI_SUMMARY_SOURCE_ID]
    results.append(
        successful_extraction(
            KPI_SUMMARY_SOURCE_ID,
            summary_records,
            message=(
                f"Built {len(summary_records)} KPI summary records from "
                f"{len(read.summaries)} fixed statements on the marts, in the snapshot of "
                f"the rows. As of {read.as_of.isoformat()}."
            ),
        )
    )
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
        "truncated_source_count": sum(result.truncated for result in results),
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
        description="Extract local upstream sources into JSONL records."
    )
    parser.add_argument(
        "--mode",
        choices=("sample", "local", "project4", "project1", "lakehouse"),
        default="sample",
        help="Extraction mode to run.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="AI-Decision-Intelligence-Layer repository root.",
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
                f"ML-Pipeline-Anomaly-Detection extraction failed: {error} "
                "Nothing was written; the previous extract file is untouched.",
                file=sys.stderr,
            )
            return 1
    elif args.mode == "project1":
        try:
            results = build_project1_extraction_results()
        except (Project1FeaturesReaderError, ValueError) as error:
            print(
                f"Real-time-personalization-pipeline extraction failed: {error} "
                "Nothing was written; the previous extract file is untouched.",
                file=sys.stderr,
            )
            return 1
    elif args.mode == "lakehouse":
        try:
            results = build_lakehouse_extraction_results()
        except (LakehouseReaderError, ValueError) as error:
            print(
                f"Batch-Lakehouse-Marketing-Analytics extraction failed: {error} "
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
        f"failed={summary['failed_source_count']}, "
        f"truncated={summary['truncated_source_count']}"
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

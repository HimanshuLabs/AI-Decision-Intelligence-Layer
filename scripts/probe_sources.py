"""Build a local source availability report for AI-Decision-Intelligence-Layer.

The script checks lightweight local prerequisites only:
- expected repository files/directories
- TCP port reachability for the local upstream services and this repository's own ports

It does not authenticate, run SQL, inspect Kafka metadata, call HTTP endpoints,
or extract source records.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from project5_ai.sources.probes import (
    ProbeReport,
    ProbeResult,
    build_probe_report,
    probe_local_path,
    probe_tcp_port,
)

DEFAULT_PATH_SOURCES: tuple[tuple[str, str, str], ...] = (
    ("project5.contracts.project1", "contracts/project1_sources.yaml", "file"),
    (
        "project5.contracts.project2_project3",
        "contracts/project2_project3_sources.yaml",
        "file",
    ),
    ("project5.contracts.project4", "contracts/project4_sources.yaml", "file"),
    ("project5.data.sample", "data/sample", "directory"),
    ("project5.data.generated", "data/generated", "directory"),
)

DEFAULT_TCP_SOURCES: tuple[tuple[str, str, int], ...] = (
    ("project1.postgres.personalization_db", "127.0.0.1", 5433),
    ("project2_project3.postgres.marketing_analytics", "127.0.0.1", 5434),
    ("project4.postgres.project4_ml", "127.0.0.1", 5435),
    ("project5.postgres.reserved", "127.0.0.1", 5436),
    ("project1.kafka.broker", "127.0.0.1", 9092),
    ("project4.api.compose", "127.0.0.1", 8014),
)


def probe_result_to_dict(result: ProbeResult) -> dict[str, Any]:
    """Serialize one probe result for JSON output."""
    return {
        "source_id": result.source_id,
        "status": result.status.value,
        "message": result.message,
        "checked_value": result.checked_value,
        "is_available": result.is_available,
        "is_usable_for_ingestion": result.is_usable_for_ingestion,
        "details": result.details or {},
    }


def probe_report_to_dict(report: ProbeReport) -> dict[str, Any]:
    """Serialize a probe report for JSON output."""
    return {
        "summary": {
            "total_count": report.total_count,
            "available_count": report.available_count,
            "unavailable_count": report.unavailable_count,
            "unverified_count": report.unverified_count,
            "error_count": report.error_count,
            "can_ingest": report.can_ingest,
            "has_failures": report.has_failures,
            "unusable_source_ids": list(report.unusable_source_ids()),
        },
        "results": [probe_result_to_dict(result) for result in report.results],
    }


def build_default_probe_results(
    repo_root: Path,
    *,
    include_ports: bool = True,
    timeout_seconds: float = 0.25,
) -> tuple[ProbeResult, ...]:
    """Build default local source probe results."""
    results: list[ProbeResult] = []
    root = repo_root.expanduser().resolve()

    for source_id, relative_path, expected_kind in DEFAULT_PATH_SOURCES:
        source_path = root / relative_path
        results.append(
            probe_local_path(
                source_id=source_id,
                path=source_path,
                expect_file=expected_kind == "file",
                expect_directory=expected_kind == "directory",
            )
        )

    if include_ports:
        for source_id, host, port in DEFAULT_TCP_SOURCES:
            results.append(
                probe_tcp_port(
                    source_id=source_id,
                    host=host,
                    port=port,
                    timeout_seconds=timeout_seconds,
                )
            )

    return tuple(results)


def build_argument_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    parser = argparse.ArgumentParser(
        description="Build a local AI-Decision-Intelligence-Layer source availability report."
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
        default=None,
        help="Optional JSON output path. Prints to stdout when omitted.",
    )
    parser.add_argument(
        "--skip-ports",
        action="store_true",
        help="Only check repository files/directories, not TCP ports.",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=float,
        default=0.25,
        help="TCP connection timeout for local port checks.",
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Pretty-print JSON output.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the source availability report command."""
    parser = build_argument_parser()
    args = parser.parse_args(argv)

    results = build_default_probe_results(
        repo_root=args.repo_root,
        include_ports=not args.skip_ports,
        timeout_seconds=args.timeout_seconds,
    )
    report = build_probe_report(results)
    payload = probe_report_to_dict(report)

    json_text = json.dumps(
        payload,
        indent=2 if args.pretty else None,
        sort_keys=True,
    )
    json_text += "\n"

    if args.output is None:
        print(json_text, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json_text, encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

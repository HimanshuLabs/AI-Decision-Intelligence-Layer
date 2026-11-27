#!/usr/bin/env python
"""Evaluate local AI-Decision-Intelligence-Layer alert rules and optionally write JSONL alert
events.

This script is intentionally local-first. It reads local runtime observations,
evaluates deterministic alert rules, and writes local JSONL alert events when
rules trigger.

It does not scrape Prometheus, write PostgreSQL records, call Slack/email, or
send webhooks.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from project5_ai.alerts import (
    DEFAULT_ALERT_RULES,
    InMemoryAlertEventWriter,
    JsonlAlertEventWriter,
    build_index_age_observation_snapshot,
    evaluate_and_write_alerts,
)

DEFAULT_MANIFEST_PATH = Path("data/generated/vector_index/manifest.json")
DEFAULT_OUTPUT_PATH = Path("data/generated/alerts/alert_events.jsonl")


def parse_observed_at(value: str | None) -> datetime | None:
    """Parse an optional timezone-aware ISO-8601 timestamp."""

    if value is None:
        return None

    normalized = value.strip()
    if not normalized:
        raise ValueError("observed-at must not be empty when provided.")

    parsed = datetime.fromisoformat(normalized.replace("Z", "+00:00"))
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("observed-at must be timezone-aware.")

    return parsed


def build_summary(
    *,
    manifest_path: Path,
    output_path: Path,
    dry_run: bool,
    snapshot_payload: dict[str, Any],
    run_payload: dict[str, Any],
) -> dict[str, Any]:
    """Build a stable JSON summary for operators and tests."""

    return {
        "status": "ok",
        "dry_run": dry_run,
        "manifest_path": str(manifest_path),
        "output_path": str(output_path),
        "snapshot": snapshot_payload,
        "run": run_payload,
    }


def evaluate_local_alerts(
    *,
    manifest_path: Path,
    output_path: Path,
    observed_at: datetime | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Evaluate local alert rules from the local vector index manifest."""

    snapshot = build_index_age_observation_snapshot(
        manifest_path,
        observed_at=observed_at,
    )

    writer = (
        InMemoryAlertEventWriter()
        if dry_run
        else JsonlAlertEventWriter(output_path)
    )

    run = evaluate_and_write_alerts(
        DEFAULT_ALERT_RULES,
        snapshot.for_rules(),
        writer,
        evaluated_at=snapshot.observed_at,
    )

    return build_summary(
        manifest_path=manifest_path,
        output_path=output_path,
        dry_run=dry_run,
        snapshot_payload=snapshot.to_dict(),
        run_payload=run.to_dict(),
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser."""

    parser = argparse.ArgumentParser(
        description="Evaluate local AI-Decision-Intelligence-Layer alert rules.",
    )
    parser.add_argument(
        "--manifest-path",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
        help="Path to the local vector index manifest JSON file.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Path to append JSONL alert events when not running dry-run.",
    )
    parser.add_argument(
        "--observed-at",
        default=None,
        help="Optional timezone-aware ISO timestamp used for deterministic runs.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Evaluate rules without writing JSONL alert events.",
    )
    return parser


def main() -> int:
    """Run local alert evaluation from CLI arguments."""

    parser = build_parser()
    args = parser.parse_args()

    try:
        observed_at = parse_observed_at(args.observed_at)
        summary = evaluate_local_alerts(
            manifest_path=args.manifest_path,
            output_path=args.output_path,
            observed_at=observed_at,
            dry_run=args.dry_run,
        )
    except Exception as exc:
        parser.exit(status=2, message=f"error: {exc}\n")

    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

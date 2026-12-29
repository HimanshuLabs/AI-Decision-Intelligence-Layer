"""Inspect local AI-Decision-Intelligence-Layer RAG pipeline runtime artifacts.

This script is intentionally read-only. It validates local generated artifacts
and emits a machine-readable JSON status for operators, tests, and future
orchestration layers.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from project5_ai.alerts import AlertSeverity, AlertStatus  # noqa: E402
from project5_ai.indexing.index_snapshot import (  # noqa: E402
    check_term_statistics,
    resolve_index_snapshot,
    snapshot_requires_verification,
)


@dataclass(frozen=True, slots=True)
class ArtifactStatus:
    """Status for one local runtime artifact."""

    name: str
    path: str
    kind: str
    required: bool
    status: str
    size_bytes: int | None = None
    line_count: int | None = None
    details: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Check local AI-Decision-Intelligence-Layer RAG pipeline artifact status.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path.cwd(),
        help=(
            "AI-Decision-Intelligence-Layer repository root. "
            "Defaults to current working directory."
        ),
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Pretty-print JSON output.",
    )
    parser.add_argument(
        "--allow-degraded",
        action="store_true",
        help="Return exit code 0 even when required artifacts are missing or invalid.",
    )
    return parser.parse_args()


def _relative_path(path: Path, repo_root: Path) -> str:
    try:
        return str(path.relative_to(repo_root))
    except ValueError:
        return str(path)


def _jsonl_line_count(path: Path) -> int:
    line_count = 0
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON at line {line_number}: {exc.msg}") from exc
            if not isinstance(payload, dict):
                raise ValueError(f"line {line_number} must contain a JSON object")
            line_count += 1
    return line_count


def check_jsonl_artifact(
    *,
    name: str,
    path: Path,
    repo_root: Path,
    required: bool,
) -> ArtifactStatus:
    """Check a JSONL artifact for existence, parseability, and row count."""
    display_path = _relative_path(path, repo_root)

    if not path.exists():
        return ArtifactStatus(
            name=name,
            path=display_path,
            kind="jsonl",
            required=required,
            status="missing",
        )

    if not path.is_file():
        return ArtifactStatus(
            name=name,
            path=display_path,
            kind="jsonl",
            required=required,
            status="invalid",
            error="path exists but is not a file",
        )

    size_bytes = path.stat().st_size

    try:
        line_count = _jsonl_line_count(path)
    except ValueError as exc:
        return ArtifactStatus(
            name=name,
            path=display_path,
            kind="jsonl",
            required=required,
            status="invalid",
            size_bytes=size_bytes,
            error=str(exc),
        )

    if line_count == 0:
        return ArtifactStatus(
            name=name,
            path=display_path,
            kind="jsonl",
            required=required,
            status="empty",
            size_bytes=size_bytes,
            line_count=line_count,
        )

    return ArtifactStatus(
        name=name,
        path=display_path,
        kind="jsonl",
        required=required,
        status="ok",
        size_bytes=size_bytes,
        line_count=line_count,
    )


def check_json_artifact(
    *,
    name: str,
    path: Path,
    repo_root: Path,
    required: bool,
) -> ArtifactStatus:
    """Check a JSON artifact for existence and object payload shape."""
    display_path = _relative_path(path, repo_root)

    if not path.exists():
        return ArtifactStatus(
            name=name,
            path=display_path,
            kind="json",
            required=required,
            status="missing",
        )

    if not path.is_file():
        return ArtifactStatus(
            name=name,
            path=display_path,
            kind="json",
            required=required,
            status="invalid",
            error="path exists but is not a file",
        )

    size_bytes = path.stat().st_size

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return ArtifactStatus(
            name=name,
            path=display_path,
            kind="json",
            required=required,
            status="invalid",
            size_bytes=size_bytes,
            error=f"invalid JSON: {exc.msg}",
        )

    if not isinstance(payload, dict):
        return ArtifactStatus(
            name=name,
            path=display_path,
            kind="json",
            required=required,
            status="invalid",
            size_bytes=size_bytes,
            error="JSON payload must be an object",
        )

    details: dict[str, Any] = {}
    if name == "watermarks":
        high_watermarks = payload.get("high_watermarks")
        documents = payload.get("documents")
        details = {
            "high_watermark_count": len(high_watermarks)
            if isinstance(high_watermarks, dict)
            else 0,
            "indexed_document_count": len(documents) if isinstance(documents, dict) else 0,
            "index_version": payload.get("index_version"),
            "schema_version": payload.get("schema_version"),
        }

    return ArtifactStatus(
        name=name,
        path=display_path,
        kind="json",
        required=required,
        status="ok",
        size_bytes=size_bytes,
        details=details,
    )


def check_vector_index(index_dir: Path, repo_root: Path) -> ArtifactStatus:
    """Check local vector index manifest, documents, and vector matrix."""
    display_path = _relative_path(index_dir, repo_root)

    if not index_dir.exists():
        return ArtifactStatus(
            name="vector_index",
            path=display_path,
            kind="directory",
            required=True,
            status="missing",
        )

    if not index_dir.is_dir():
        return ArtifactStatus(
            name="vector_index",
            path=display_path,
            kind="directory",
            required=True,
            status="invalid",
            error="path exists but is not a directory",
        )

    manifest_path = index_dir / "manifest.json"
    documents_path = index_dir / "documents.jsonl"
    vectors_path = index_dir / "vectors.npy"

    if snapshot_requires_verification(index_dir):
        try:
            resolved = resolve_index_snapshot(index_dir)
            if resolved is not None:
                # The search refuses term statistics it cannot parse; so does this check.
                check_term_statistics(index_dir, resolved)
        except (OSError, ValueError) as exc:
            return ArtifactStatus(
                name="vector_index",
                path=display_path,
                kind="directory",
                required=True,
                status="invalid",
                error=f"inconsistent vector index: {exc}",
            )
        if resolved is not None:
            manifest_path = resolved.manifest_path
            documents_path = resolved.documents_path
            vectors_path = resolved.vectors_path

    missing_files = [
        path.name
        for path in (manifest_path, documents_path, vectors_path)
        if not path.exists()
    ]
    if missing_files:
        return ArtifactStatus(
            name="vector_index",
            path=display_path,
            kind="directory",
            required=True,
            status="invalid",
            error=f"missing required index files: {', '.join(sorted(missing_files))}",
        )

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return ArtifactStatus(
            name="vector_index",
            path=display_path,
            kind="directory",
            required=True,
            status="invalid",
            error=f"invalid manifest JSON: {exc.msg}",
        )

    if not isinstance(manifest, dict):
        return ArtifactStatus(
            name="vector_index",
            path=display_path,
            kind="directory",
            required=True,
            status="invalid",
            error="manifest JSON payload must be an object",
        )

    try:
        document_count = _jsonl_line_count(documents_path)
    except ValueError as exc:
        return ArtifactStatus(
            name="vector_index",
            path=display_path,
            kind="directory",
            required=True,
            status="invalid",
            error=f"invalid documents.jsonl: {exc}",
        )

    try:
        import numpy as np

        vectors = np.load(vectors_path)
    except Exception as exc:  # pragma: no cover - defensive operator guard.
        return ArtifactStatus(
            name="vector_index",
            path=display_path,
            kind="directory",
            required=True,
            status="invalid",
            error=f"unable to read vectors.npy: {exc}",
        )

    if vectors.ndim != 2:
        return ArtifactStatus(
            name="vector_index",
            path=display_path,
            kind="directory",
            required=True,
            status="invalid",
            error="vectors.npy must be a two-dimensional matrix",
        )

    vector_count = int(vectors.shape[0])
    dimension = int(vectors.shape[1])
    manifest_vector_count = manifest.get("vector_count")
    manifest_dimension = manifest.get("dimension")

    mismatches: list[str] = []
    if manifest_vector_count != vector_count:
        mismatches.append(
            f"manifest vector_count={manifest_vector_count} does not match vectors={vector_count}",
        )
    if manifest_dimension != dimension:
        mismatches.append(
            f"manifest dimension={manifest_dimension} does not match vectors dimension={dimension}",
        )
    if document_count != vector_count:
        mismatches.append(
            f"documents={document_count} does not match vectors={vector_count}",
        )

    details = {
        "backend_name": manifest.get("backend_name"),
        "collection_name": manifest.get("collection_name"),
        "index_version": manifest.get("index_version"),
        "vector_count": vector_count,
        "document_count": document_count,
        "dimension": dimension,
        "updated_at": manifest.get("updated_at"),
        "source_input": manifest.get("source_input"),
        "upserted_count": manifest.get("upserted_count"),
        "skipped_count": manifest.get("skipped_count"),
        "deleted_count": manifest.get("deleted_count"),
    }

    if mismatches:
        return ArtifactStatus(
            name="vector_index",
            path=display_path,
            kind="directory",
            required=True,
            status="invalid",
            details=details,
            error="; ".join(mismatches),
        )

    return ArtifactStatus(
        name="vector_index",
        path=display_path,
        kind="directory",
        required=True,
        status="ok",
        details=details,
    )


def _aware_time(value: object) -> datetime:
    if not isinstance(value, str):
        raise ValueError("time must be an ISO-8601 text")
    parsed = datetime.fromisoformat(value)
    if parsed.utcoffset() is None:
        raise ValueError("time must have a time zone")
    return parsed


def check_alert_events(path: Path, repo_root: Path, index: ArtifactStatus) -> ArtifactStatus:
    """Check the alert file and count the alerts raised since the index was written.

    The file only grows and nothing marks an alert as resolved, so an alert
    about an index that has been rewritten since says nothing about the index
    of today. When the time of the index is not known, every alert counts.
    """
    artifact = check_jsonl_artifact(
        name="alert_events", path=path, repo_root=repo_root, required=False
    )
    if artifact.status != "ok":
        return artifact

    try:
        index_written_at = _aware_time(index.details.get("updated_at"))
    except ValueError:
        index_written_at = None

    severities: list[AlertSeverity] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        event = json.loads(line)
        try:
            severity = AlertSeverity(event.get("severity"))
            resolved = AlertStatus(event.get("status")) is AlertStatus.RESOLVED
            created_at = _aware_time(event.get("created_at"))
        except ValueError as exc:
            return replace(
                artifact,
                status="invalid",
                error=f"line {line_number} is not an alert event: {exc}",
            )
        if not resolved and (index_written_at is None or created_at >= index_written_at):
            severities.append(severity)

    order = list(AlertSeverity)
    return replace(
        artifact,
        details={
            "alerts_since_index_write": len(severities),
            "highest_severity": max(severities, key=order.index).value if severities else None,
        },
    )


def build_status(repo_root: Path) -> dict[str, Any]:
    """Build the full local pipeline status payload."""
    repo_root = repo_root.expanduser().resolve()
    generated = repo_root / "data" / "generated"
    vector_index = check_vector_index(generated / "vector_index", repo_root)
    alert_events = check_alert_events(
        generated / "alerts" / "alert_events.jsonl", repo_root, vector_index
    )

    artifacts = [
        check_jsonl_artifact(
            name="source_extracts",
            path=generated / "source_extracts.jsonl",
            repo_root=repo_root,
            required=True,
        ),
        check_jsonl_artifact(
            name="documents",
            path=generated / "documents.jsonl",
            repo_root=repo_root,
            required=True,
        ),
        check_jsonl_artifact(
            name="validated_documents",
            path=generated / "documents_validated.jsonl",
            repo_root=repo_root,
            required=True,
        ),
        check_jsonl_artifact(
            name="chunks",
            path=generated / "chunks.jsonl",
            repo_root=repo_root,
            required=True,
        ),
        vector_index,
        check_json_artifact(
            name="watermarks",
            path=generated / "state" / "watermarks.json",
            repo_root=repo_root,
            required=True,
        ),
        alert_events,
    ]

    required_artifacts = [artifact for artifact in artifacts if artifact.required]
    failed_required = [
        artifact
        for artifact in required_artifacts
        if artifact.status not in {"ok"}
    ]

    optional_warnings = [
        artifact
        for artifact in artifacts
        if not artifact.required and artifact.status not in {"ok"}
    ]

    overall_status = "ok" if not failed_required else "degraded"

    return {
        "status": overall_status,
        "repo_root": str(repo_root),
        "artifact_count": len(artifacts),
        "required_artifact_count": len(required_artifacts),
        "failed_required_artifact_count": len(failed_required),
        "optional_warning_count": len(optional_warnings),
        "alerts_since_index_write": alert_events.details.get("alerts_since_index_write", 0),
        "highest_alert_severity": alert_events.details.get("highest_severity"),
        "artifacts": [asdict(artifact) for artifact in artifacts],
    }


def main() -> int:
    """Run the status check."""
    args = parse_args()

    status_payload = build_status(args.repo_root)
    indent = 2 if args.pretty else None
    print(json.dumps(status_payload, indent=indent, sort_keys=True))

    if status_payload["status"] != "ok" and not args.allow_degraded:
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

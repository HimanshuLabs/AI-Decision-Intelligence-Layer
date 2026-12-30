"""Run the local AI-Decision-Intelligence-Layer RAG artifact pipeline.

This wrapper is local-first orchestration glue. It delegates to existing stage
scripts, records operator-friendly status, and keeps all runtime artifacts under
data/generated.

The report carries source_reads: for every source the extract stage of this
run read, the records read, the slice limit (null for a source read in full)
and whether the read was truncated; for a source read from one batch run, the
ML-Pipeline-Anomaly-Detection predictions, also batch_run_id and selection_row_count. It is empty
when the extract stage did not run in this invocation.

A full run stops at the first stage that fails, but its status check still
runs, so the report says what state the failed run left behind. The run stays
failed. After a failed preflight nothing has run, and the status check is left
out too.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from project5_ai.indexing.source_reads import (  # noqa: E402
    RUN_READ_FIELDS,
    checked_source_read,
)


@dataclass(frozen=True, slots=True)
class PipelineStageResult:
    """Execution result for one local pipeline stage."""

    name: str
    command: list[str]
    status: str
    returncode: int | None = None
    duration_ms: float | None = None
    stdout_tail: list[str] = field(default_factory=list)
    stderr_tail: list[str] = field(default_factory=list)
    skipped: bool = False


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Run the local AI-Decision-Intelligence-Layer RAG pipeline.",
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
        "--mode",
        choices=("sample", "local", "project4", "project1", "lakehouse"),
        default="sample",
        help="Extraction mode passed to scripts/extract_sources.py.",
    )
    parser.add_argument(
        "--stage",
        choices=(
            "all",
            "preflight",
            "extract",
            "generate",
            "validate",
            "chunk",
            "index",
            "evaluate",
            "alerts",
            "status",
        ),
        default="all",
        help="Run the full pipeline or one selected stage.",
    )
    parser.add_argument(
        "--collection-name",
        default="project5_local",
        help="Logical vector collection name.",
    )
    parser.add_argument(
        "--index-version",
        default="local-index-v001",
        help="Logical local index version.",
    )
    parser.add_argument(
        "--dimension",
        type=int,
        default=64,
        help="Deterministic embedding dimension.",
    )
    parser.add_argument(
        "--delete-missing",
        action="store_true",
        help=(
            "Pass --delete-missing to the index stage: remove indexed entries that this "
            "run no longer produces, for the sources this run covers. Off by default."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned commands without executing them.",
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Pretty-print JSON output.",
    )
    return parser.parse_args()


def tail_lines(text: str, *, limit: int = 20) -> list[str]:
    """Return the last non-empty output lines."""
    lines = [line for line in text.splitlines() if line.strip()]
    return lines[-limit:]


def relative_command(command: list[str], repo_root: Path) -> list[str]:
    """Return a command with repo-root paths made relative where possible."""
    normalized: list[str] = []
    resolved_root = repo_root.resolve()

    for value in command:
        try:
            path = Path(value)
            if path.is_absolute():
                normalized.append(str(path.resolve().relative_to(resolved_root)))
                continue
        except (OSError, ValueError):
            pass
        normalized.append(value)

    return normalized


def artifact_paths(repo_root: Path) -> dict[str, Path]:
    """Return canonical local generated artifact paths."""
    generated = repo_root / "data" / "generated"
    return {
        "sources": generated / "source_extracts.jsonl",
        "source_summary": generated / "source_extract_summary.json",
        "documents": generated / "documents.jsonl",
        "validated_documents": generated / "documents_validated.jsonl",
        "chunks": generated / "chunks.jsonl",
        "index_dir": generated / "vector_index",
        "state_dir": generated / "state",
        "alert_events": generated / "alerts" / "alert_events.jsonl",
        "eval_dataset": repo_root / "evaluation" / "datasets" / "rag_eval_cases.jsonl",
    }


def build_stage_commands(args: argparse.Namespace) -> dict[str, list[str]]:
    """Build command lines for each local pipeline stage."""
    repo_root = args.repo_root.expanduser().resolve()
    paths = artifact_paths(repo_root)
    python = sys.executable

    preflight_code = (
        "import json, sys; "
        "from pathlib import Path; "
        "root = Path(sys.argv[1]); "
        "required = ["
        "'scripts/extract_sources.py', "
        "'scripts/generate_documents.py', "
        "'scripts/validate_documents.py', "
        "'scripts/chunk_documents.py', "
        "'scripts/incremental_index.py', "
        "'scripts/run_rag_evaluation.py', "
        "'scripts/evaluate_alerts.py', "
        "'scripts/check_pipeline_status.py', "
        "'evaluation/datasets/rag_eval_cases.jsonl'"
        "]; "
        "missing = [item for item in required if not (root / item).exists()]; "
        "payload = {'status': 'ok' if not missing else 'failed', "
        "'repo_root': str(root), 'checked_count': len(required), "
        "'missing': missing}; "
        "print(json.dumps(payload, sort_keys=True)); "
        "raise SystemExit(0 if not missing else 1)"
    )

    return {
        "preflight": [
            python,
            "-c",
            preflight_code,
            str(repo_root),
        ],
        "extract": [
            python,
            "scripts/extract_sources.py",
            "--mode",
            args.mode,
            "--repo-root",
            str(repo_root),
            "--output",
            str(paths["sources"]),
            "--summary-output",
            str(paths["source_summary"]),
        ],
        "generate": [
            python,
            "scripts/generate_documents.py",
            "--input",
            str(paths["sources"]),
            "--output",
            str(paths["documents"]),
        ],
        "validate": [
            python,
            "scripts/validate_documents.py",
            "--input",
            str(paths["documents"]),
            "--output",
            str(paths["validated_documents"]),
        ],
        "chunk": [
            python,
            "scripts/chunk_documents.py",
            "--input",
            str(paths["validated_documents"]),
            "--output",
            str(paths["chunks"]),
        ],
        "index": [
            python,
            "scripts/incremental_index.py",
            "--chunks",
            str(paths["chunks"]),
            "--index-dir",
            str(paths["index_dir"]),
            "--state-dir",
            str(paths["state_dir"]),
            "--collection-name",
            args.collection_name,
            "--index-version",
            args.index_version,
            "--dimension",
            str(args.dimension),
            *(["--delete-missing"] if args.delete_missing else []),
            "--source-summary",
            str(paths["source_summary"]),
        ],
        "evaluate": [
            python,
            "scripts/run_rag_evaluation.py",
            "--repo-root",
            str(repo_root),
            "--dataset-path",
            str(paths["eval_dataset"]),
            "--index-dir",
            str(paths["index_dir"]),
            "--mode",
            "hybrid",
        ],
        "alerts": [
            python,
            "scripts/evaluate_alerts.py",
            "--manifest-path",
            str(paths["index_dir"] / "manifest.json"),
            "--output-path",
            str(paths["alert_events"]),
        ],
        "status": [
            python,
            "scripts/check_pipeline_status.py",
            "--repo-root",
            str(repo_root),
        ],
    }


def selected_stage_names(stage: str, mode: str = "sample") -> list[str]:
    """Return stage names to run for a requested stage selector.

    The evaluate stage runs the sample-corpus evaluation dataset, so it is not
    part of a full ML-Pipeline-Anomaly-Detection run, a full Real-time-personalization-pipeline
    run or a full Batch-Lakehouse-Marketing-Analytics run.
    """
    if stage == "all":
        stages = [
            "preflight",
            "extract",
            "generate",
            "validate",
            "chunk",
            "index",
            "evaluate",
            "alerts",
            "status",
        ]
        if mode in ("project4", "project1", "lakehouse"):
            stages.remove("evaluate")
        return stages
    return [stage]


def run_stage(
    *,
    name: str,
    command: list[str],
    repo_root: Path,
    dry_run: bool,
) -> PipelineStageResult:
    """Run one pipeline stage or return a dry-run result."""
    display_command = relative_command(command, repo_root)

    if dry_run:
        return PipelineStageResult(
            name=name,
            command=display_command,
            status="planned",
            skipped=True,
        )

    started_at = time.perf_counter()

    result = subprocess.run(
        command,
        cwd=repo_root,
        check=False,
        capture_output=True,
        text=True,
    )
    duration_ms = round((time.perf_counter() - started_at) * 1000, 3)
    status = "ok" if result.returncode == 0 else "failed"

    return PipelineStageResult(
        name=name,
        command=display_command,
        status=status,
        returncode=result.returncode,
        duration_ms=duration_ms,
        stdout_tail=tail_lines(result.stdout),
        stderr_tail=tail_lines(result.stderr),
    )


def read_source_reads(summary_path: Path) -> dict[str, dict[str, Any]]:
    """Return, per source of an extraction summary, what its read took.

    A summary that cannot be read gives an empty object: the report then says
    nothing about the reads instead of guessing. Each read passes the index
    builder's own check (checked_source_read); an item that does not is left
    out, so the report says nothing about that source.
    """
    try:
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    results = payload.get("results") if isinstance(payload, dict) else None
    if not isinstance(results, list):
        return {}

    reads: dict[str, dict[str, Any]] = {}
    for item in results:
        if not isinstance(item, dict) or item.get("status") != "success":
            continue
        source_id = item.get("source_id")
        candidate = {
            "records_read": item.get("record_count"),
            "slice_limit": item.get("slice_limit"),
            "truncated": item.get("truncated"),
        }
        if any(name in item for name in RUN_READ_FIELDS):
            candidate.update({name: item.get(name) for name in RUN_READ_FIELDS})
        read = checked_source_read(candidate)
        if not isinstance(source_id, str) or not source_id or read is None:
            continue
        reads[source_id] = read
    return reads


def run_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    """Run selected local pipeline stages and return summary payload."""
    repo_root = args.repo_root.expanduser().resolve()
    commands_by_stage = build_stage_commands(args)
    stage_names = selected_stage_names(args.stage, args.mode)

    stage_results: list[PipelineStageResult] = []
    for stage_name in stage_names:
        result = run_stage(
            name=stage_name,
            command=commands_by_stage[stage_name],
            repo_root=repo_root,
            dry_run=args.dry_run,
        )
        stage_results.append(result)

        if result.status == "failed":
            if stage_name not in ("preflight", "status") and "status" in stage_names:
                stage_results.append(
                    run_stage(
                        name="status",
                        command=commands_by_stage["status"],
                        repo_root=repo_root,
                        dry_run=args.dry_run,
                    )
                )
            break

    failed_stages = [result for result in stage_results if result.status == "failed"]
    status = "ok" if not failed_stages else "failed"

    if args.dry_run:
        status = "planned"

    extract_ran = any(
        result.name == "extract" and result.status == "ok" for result in stage_results
    )
    source_reads = (
        read_source_reads(artifact_paths(repo_root)["source_summary"]) if extract_ran else {}
    )

    return {
        "source_reads": source_reads,
        "status": status,
        "repo_root": str(repo_root),
        "mode": args.mode,
        "stage": args.stage,
        "dry_run": args.dry_run,
        "stage_count": len(stage_results),
        "failed_stage_count": len(failed_stages),
        "stages": [asdict(result) for result in stage_results],
    }


def main() -> int:
    """Run the local pipeline wrapper."""
    args = parse_args()
    report = run_pipeline(args)

    indent = 2 if args.pretty else None
    print(json.dumps(report, indent=indent, sort_keys=True))

    return 0 if report["status"] in {"ok", "planned"} else 1


if __name__ == "__main__":
    raise SystemExit(main())

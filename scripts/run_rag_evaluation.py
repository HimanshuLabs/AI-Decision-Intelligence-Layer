#!/usr/bin/env python
"""Run deterministic local RAG retrieval evaluation.

This operator script evaluates the local generated vector index against the
committed RAG evaluation dataset. It is local-first orchestration glue: it calls
the existing local search CLI and scores results with the existing deterministic
evaluation metrics.

It does not call Ollama, paid APIs, cloud services, or the FastAPI server.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from project5_ai.evaluation import (
    RagEvalCase,
    load_rag_eval_cases,
    score_retrieval_case,
)

DEFAULT_DATASET_PATH = Path("evaluation/datasets/rag_eval_cases.jsonl")
DEFAULT_INDEX_DIR = Path("data/generated/vector_index")


@dataclass(frozen=True, slots=True)
class RetrievedEvalChunk:
    """Minimal retrieved chunk shape required by evaluation metrics."""

    rank: int
    metadata: dict[str, Any]


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser."""
    parser = argparse.ArgumentParser(
        description=(
            "Run deterministic local AI-Decision-Intelligence-Layer RAG retrieval evaluation."
        ),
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
        "--dataset-path",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="RAG evaluation JSONL dataset path.",
    )
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=DEFAULT_INDEX_DIR,
        help="Local vector index directory.",
    )
    parser.add_argument(
        "--mode",
        choices=("vector", "keyword", "hybrid"),
        default="hybrid",
        help="Retrieval mode passed to scripts/search_vector_index.py.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned evaluation cases without running retrieval.",
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Pretty-print JSON output.",
    )
    return parser


def resolve_path(repo_root: Path, value: Path) -> Path:
    """Resolve a path relative to repo root when it is not absolute."""
    expanded = value.expanduser()
    if expanded.is_absolute():
        return expanded
    return repo_root / expanded


def search_command(
    *,
    repo_root: Path,
    index_dir: Path,
    eval_case: RagEvalCase,
    mode: str,
) -> list[str]:
    """Build a local search command for one evaluation case."""
    command = [
        sys.executable,
        "scripts/search_vector_index.py",
        "--index-dir",
        str(index_dir),
        "--query",
        eval_case.query,
        "--top-k",
        str(eval_case.top_k),
        "--mode",
        mode,
    ]

    for key, value in sorted(eval_case.filters.items()):
        command.extend(["--filter", f"{key}={value}"])

    return command


def parse_search_stdout(stdout: str) -> list[RetrievedEvalChunk]:
    """Parse JSON retrieval records from search CLI stdout."""
    chunks: list[RetrievedEvalChunk] = []
    fallback_rank = 1

    for line in stdout.splitlines():
        stripped = line.strip()
        if not stripped.startswith("{"):
            continue

        payload = json.loads(stripped)
        metadata = payload.get("metadata", {})
        if not isinstance(metadata, dict):
            metadata = {}

        rank = int(payload.get("rank") or fallback_rank)
        fallback_rank += 1

        chunks.append(RetrievedEvalChunk(rank=rank, metadata=metadata))

    return chunks


def run_case(
    *,
    repo_root: Path,
    index_dir: Path,
    eval_case: RagEvalCase,
    mode: str,
) -> dict[str, Any]:
    """Run and score one local RAG retrieval evaluation case."""
    command = search_command(
        repo_root=repo_root,
        index_dir=index_dir,
        eval_case=eval_case,
        mode=mode,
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

    if result.returncode != 0:
        return {
            "eval_case_id": eval_case.eval_case_id,
            "status": "failed",
            "command": command,
            "returncode": result.returncode,
            "retrieval_latency_ms": duration_ms,
            "stdout_tail": result.stdout.splitlines()[-20:],
            "stderr_tail": result.stderr.splitlines()[-20:],
            "metrics": None,
        }

    chunks = parse_search_stdout(result.stdout)
    metrics = score_retrieval_case(
        eval_case,
        chunks,
        k=eval_case.top_k,
        retrieval_latency_ms=duration_ms,
    )

    # recall_at_k is 0 when an expected record is missing, and also when a case
    # that expects no evidence got some. Both fail the case.
    case_status = "ok"
    if metrics.recall_at_k <= 0:
        case_status = "failed"

    return {
        "eval_case_id": eval_case.eval_case_id,
        "status": case_status,
        "command": command,
        "returncode": result.returncode,
        "retrieved_count": len(chunks),
        "expects_no_evidence": not eval_case.expected_evidence,
        "retrieval_latency_ms": duration_ms,
        "metrics": asdict(metrics),
    }


def build_dry_run_report(
    *,
    repo_root: Path,
    dataset_path: Path,
    index_dir: Path,
    mode: str,
    cases: list[RagEvalCase],
) -> dict[str, Any]:
    """Build a dry-run report without invoking retrieval."""
    return {
        "status": "planned",
        "dry_run": True,
        "repo_root": str(repo_root),
        "dataset_path": str(dataset_path),
        "index_dir": str(index_dir),
        "mode": mode,
        "case_count": len(cases),
        "cases": [
            {
                "eval_case_id": case.eval_case_id,
                "query": case.query,
                "top_k": case.top_k,
                "min_score": case.min_score,
                "filters": dict(case.filters),
                "command": search_command(
                    repo_root=repo_root,
                    index_dir=index_dir,
                    eval_case=case,
                    mode=mode,
                ),
            }
            for case in cases
        ],
    }


def run_evaluation(args: argparse.Namespace) -> dict[str, Any]:
    """Run local RAG retrieval evaluation and return JSON-safe report."""
    repo_root = args.repo_root.expanduser().resolve()
    dataset_path = resolve_path(repo_root, args.dataset_path)
    index_dir = resolve_path(repo_root, args.index_dir)

    cases = load_rag_eval_cases(dataset_path)

    if args.dry_run:
        return build_dry_run_report(
            repo_root=repo_root,
            dataset_path=dataset_path,
            index_dir=index_dir,
            mode=args.mode,
            cases=cases,
        )

    case_reports = [
        run_case(
            repo_root=repo_root,
            index_dir=index_dir,
            eval_case=case,
            mode=args.mode,
        )
        for case in cases
    ]

    failed_cases = [case for case in case_reports if case["status"] != "ok"]
    retrieval_metrics = [
        case["metrics"]
        for case in case_reports
        if case["metrics"] is not None
    ]

    summary = None
    if retrieval_metrics:
        precision_values = [item["precision_at_k"] for item in retrieval_metrics]
        recall_values = [item["recall_at_k"] for item in retrieval_metrics]
        reciprocal_values = [item["reciprocal_rank"] for item in retrieval_metrics]
        latency_values = [
            item["retrieval_latency_ms"]
            for item in retrieval_metrics
            if item["retrieval_latency_ms"] is not None
        ]
        summary = {
            "case_count": len(retrieval_metrics),
            "average_precision_at_k": sum(precision_values) / len(precision_values),
            "average_recall_at_k": sum(recall_values) / len(recall_values),
            "mean_reciprocal_rank": sum(reciprocal_values) / len(reciprocal_values),
            "retrieval_latency_ms_min": min(latency_values) if latency_values else None,
            "retrieval_latency_ms_avg": (
                sum(latency_values) / len(latency_values) if latency_values else None
            ),
            "retrieval_latency_ms_max": max(latency_values) if latency_values else None,
            "answer_metrics_evaluated": False,
        }

    return {
        "status": "ok" if not failed_cases else "failed",
        "dry_run": False,
        "repo_root": str(repo_root),
        "dataset_path": str(dataset_path),
        "index_dir": str(index_dir),
        "mode": args.mode,
        "case_count": len(cases),
        "failed_case_count": len(failed_cases),
        "case_reports": case_reports,
        "summary": summary,
    }


def main() -> int:
    """Run local RAG retrieval evaluation."""
    parser = build_parser()
    args = parser.parse_args()

    try:
        report = run_evaluation(args)
    except Exception as exc:
        parser.exit(status=2, message=f"error: {exc}\n")

    indent = 2 if getattr(args, "pretty", False) else None
    print(json.dumps(report, indent=indent, sort_keys=True))

    return 0 if report["status"] in {"ok", "planned"} else 1


if __name__ == "__main__":
    raise SystemExit(main())

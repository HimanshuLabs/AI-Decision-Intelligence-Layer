"""Deterministic repository-level checks for final local validation."""

from __future__ import annotations

import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Final

REQUIRED_VALIDATION_ASSETS: Final[tuple[str, ...]] = (
    "scripts/extract_sources.py",
    "scripts/generate_documents.py",
    "scripts/validate_documents.py",
    "scripts/chunk_documents.py",
    "scripts/embed_chunks.py",
    "scripts/build_vector_index.py",
    "scripts/incremental_index.py",
    "scripts/search_vector_index.py",
    "scripts/run_local_pipeline.py",
    "scripts/check_pipeline_status.py",
    "scripts/smoke_api.py",
    "scripts/evaluate_alerts.py",
    "src/project5_ai/api/app.py",
    "evaluation/datasets/rag_eval_cases.jsonl",
    "dags/project5_local_rag_pipeline.py",
    "Dockerfile",
    "docker-compose.api.yml",
    "docker-compose.observability.yml",
    "k8s/base/kustomization.yaml",
    ".github/workflows/project5-validation.yml",
)

ALLOWED_TRACKED_PLACEHOLDERS: Final[frozenset[str]] = frozenset(
    {
        "data/generated/.gitkeep",
        "logs/.gitkeep",
    }
)

LOCAL_RUNTIME_PREFIXES: Final[tuple[str, ...]] = (
    ".venv/",
    ".venv-airflow/",
    ".airflow-local/",
    "data/generated/",
    "data/generated-",
    "data/generated.",
    "logs/",
    "__pycache__/",
    ".pytest_cache/",
    ".ruff_cache/",
)


@dataclass(frozen=True, slots=True)
class ValidationCheck:
    """A single final-validation result."""

    name: str
    status: str
    observed: str
    command: tuple[str, ...] | None = None
    duration_ms: int | None = None

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable validation result."""
        payload: dict[str, object] = {
            "name": self.name,
            "status": self.status,
            "observed": self.observed,
        }

        if self.command is not None:
            payload["command"] = list(self.command)

        if self.duration_ms is not None:
            payload["duration_ms"] = self.duration_ms

        return payload


@dataclass(frozen=True, slots=True)
class FinalValidationReport:
    """Machine-readable report for the automated final-validation slice."""

    generated_at: datetime
    repo_root: str
    branch: str
    head_commit: str
    checks: tuple[ValidationCheck, ...]

    @property
    def overall_status(self) -> str:
        """Return pass only when every recorded check passes."""
        return (
            "pass"
            if all(check.status == "pass" for check in self.checks)
            else "fail"
        )

    def to_dict(self) -> dict[str, object]:
        """Return the report as a JSON-serializable dictionary."""
        return {
            "generated_at": self.generated_at.isoformat(),
            "repo_root": self.repo_root,
            "branch": self.branch,
            "head_commit": self.head_commit,
            "overall_status": self.overall_status,
            "checks": [check.to_dict() for check in self.checks],
        }


@dataclass(frozen=True, slots=True)
class CommandExecution:
    """Captured local command execution details."""

    command: tuple[str, ...]
    return_code: int
    stdout: str
    stderr: str
    duration_ms: int


def find_tracked_runtime_violations(paths: Sequence[str]) -> list[str]:
    """Return tracked generated, cache, runtime, or secret-like paths."""
    violations: list[str] = []
    cache_directory_names = {"__pycache__", ".pytest_cache", ".ruff_cache"}
    runtime_roots = tuple(
        prefix.rstrip("/")
        for prefix in LOCAL_RUNTIME_PREFIXES
    )

    for raw_path in paths:
        path = raw_path.replace("\\", "/")

        if path.startswith("./"):
            path = path[2:]

        if path in ALLOWED_TRACKED_PLACEHOLDERS:
            continue

        parts = PurePosixPath(path).parts
        is_egg_info = any(part.endswith(".egg-info") for part in parts)
        is_cache = any(part in cache_directory_names for part in parts)
        is_runtime_root = path in runtime_roots
        is_runtime_child = path.startswith(LOCAL_RUNTIME_PREFIXES)
        is_env_secret = path == ".env" or (
            path.startswith(".env.") and path != ".env.example"
        )
        is_airflow_metadata = "airflow.db" in parts

        if (
            is_egg_info
            or is_cache
            or is_runtime_root
            or is_runtime_child
            or is_env_secret
            or is_airflow_metadata
        ):
            violations.append(path)

    return sorted(violations)

def _run_command(
    command: Sequence[str],
    repo_root: Path,
) -> CommandExecution:
    """Run a local command and capture only process output."""
    started_at = time.monotonic()
    completed = subprocess.run(
        command,
        cwd=repo_root,
        check=False,
        capture_output=True,
        text=True,
    )
    duration_ms = round((time.monotonic() - started_at) * 1000)

    return CommandExecution(
        command=tuple(command),
        return_code=completed.returncode,
        stdout=completed.stdout,
        stderr=completed.stderr,
        duration_ms=duration_ms,
    )


def _output_summary(execution: CommandExecution) -> str:
    """Return the final meaningful output line without retaining full logs."""
    output = execution.stdout if execution.stdout.strip() else execution.stderr
    lines = [line.strip() for line in output.splitlines() if line.strip()]

    if not lines:
        return "no output"

    return lines[-1][:500]


def _command_check(
    name: str,
    command: Sequence[str],
    repo_root: Path,
) -> ValidationCheck:
    """Execute one command and convert its result into a validation check."""
    execution = _run_command(command, repo_root)
    status = "pass" if execution.return_code == 0 else "fail"

    return ValidationCheck(
        name=name,
        status=status,
        observed=_output_summary(execution),
        command=execution.command,
        duration_ms=execution.duration_ms,
    )


def _clean_worktree_check(
    name: str,
    repo_root: Path,
) -> ValidationCheck:
    """Verify that tracked files are not modified or untracked."""
    execution = _run_command(("git", "status", "--porcelain"), repo_root)

    if execution.return_code != 0:
        return ValidationCheck(
            name=name,
            status="fail",
            observed=_output_summary(execution),
            command=execution.command,
            duration_ms=execution.duration_ms,
        )

    observed = execution.stdout.strip()

    return ValidationCheck(
        name=name,
        status="pass" if not observed else "fail",
        observed="working tree clean" if not observed else observed,
        command=execution.command,
        duration_ms=execution.duration_ms,
    )


def _tracked_runtime_guard_check(repo_root: Path) -> ValidationCheck:
    """Reject tracked generated, cache, secret, or local-runtime files."""
    execution = _run_command(("git", "ls-files"), repo_root)

    if execution.return_code != 0:
        return ValidationCheck(
            name="tracked_runtime_guard",
            status="fail",
            observed=_output_summary(execution),
            command=execution.command,
            duration_ms=execution.duration_ms,
        )

    violations = find_tracked_runtime_violations(execution.stdout.splitlines())
    observed = (
        "no tracked generated/cache/runtime/secret files"
        if not violations
        else f"tracked violations: {', '.join(violations)}"
    )

    return ValidationCheck(
        name="tracked_runtime_guard",
        status="pass" if not violations else "fail",
        observed=observed,
        command=execution.command,
        duration_ms=execution.duration_ms,
    )


def _required_assets_check(repo_root: Path) -> ValidationCheck:
    """Verify that the final validation surface exists in the repository."""
    missing = [
        asset
        for asset in REQUIRED_VALIDATION_ASSETS
        if not (repo_root / asset).is_file()
    ]

    observed = (
        f"{len(REQUIRED_VALIDATION_ASSETS)} required validation assets present"
        if not missing
        else f"missing required assets: {', '.join(missing)}"
    )

    return ValidationCheck(
        name="required_validation_assets",
        status="pass" if not missing else "fail",
        observed=observed,
    )


def _git_value(
    command: Sequence[str],
    repo_root: Path,
    fallback: str,
) -> str:
    """Return a concise Git value without failing the entire report."""
    execution = _run_command(command, repo_root)

    if execution.return_code != 0:
        return fallback

    return execution.stdout.strip() or fallback


def run_final_validation(
    repo_root: Path,
    *,
    include_pytest: bool = True,
    include_ruff: bool = True,
) -> FinalValidationReport:
    """Run deterministic repository-level final validation checks."""
    resolved_root = repo_root.resolve()
    checks: list[ValidationCheck] = [
        _clean_worktree_check("git_worktree_clean_before", resolved_root),
        _tracked_runtime_guard_check(resolved_root),
        _required_assets_check(resolved_root),
    ]

    if include_pytest:
        checks.append(
            _command_check(
                "pytest_full",
                (sys.executable, "-m", "pytest", "-q"),
                resolved_root,
            )
        )

    if include_ruff:
        checks.append(
            _command_check(
                "ruff_full",
                (sys.executable, "-m", "ruff", "check", "."),
                resolved_root,
            )
        )

    checks.append(_clean_worktree_check("git_worktree_clean_after", resolved_root))

    return FinalValidationReport(
        generated_at=datetime.now(UTC),
        repo_root=str(resolved_root),
        branch=_git_value(
            ("git", "branch", "--show-current"),
            resolved_root,
            fallback="unknown",
        ),
        head_commit=_git_value(
            ("git", "rev-parse", "--short", "HEAD"),
            resolved_root,
            fallback="unknown",
        ),
        checks=tuple(checks),
    )

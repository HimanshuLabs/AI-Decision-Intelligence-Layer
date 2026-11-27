"""Tests that a build directory or a dated copy beside data/generated stays untracked."""

from __future__ import annotations

import re
from pathlib import Path

from project5_ai.validation.final_validation import find_tracked_runtime_violations

REPO_ROOT = Path(__file__).resolve().parents[1]
SIBLING_PATTERNS = ("data/generated-*/", "data/generated.*/")
SIBLING_PATHS = (
    "data/generated-next/vector_index/manifest.json",
    "data/generated-20261127-120000/vector_index/vectors.npy",
    "data/generated.old/source_extract_summary.json",
)


def _lines(relative_path: str) -> list[str]:
    text = (REPO_ROOT / relative_path).read_text(encoding="utf-8")
    return [line.strip() for line in text.splitlines()]


def _workflow_guard_pattern() -> re.Pattern[str]:
    text = (REPO_ROOT / ".github/workflows/project5-validation.yml").read_text(
        encoding="utf-8"
    )
    match = re.search(r"grep -E '(\(\^\|/\)\(data/generated[^']*)'", text)
    assert match is not None
    return re.compile(match.group(1))


def test_gitignore_ignores_generated_siblings() -> None:
    lines = _lines(".gitignore")

    for pattern in SIBLING_PATTERNS:
        assert pattern in lines
    assert "data/generated/*" in lines
    assert "!data/generated/.gitkeep" in lines


def test_dockerignore_excludes_generated_siblings() -> None:
    lines = _lines(".dockerignore")

    for pattern in SIBLING_PATTERNS:
        assert pattern in lines
    assert "data/generated/" in lines


def test_final_validation_reports_tracked_generated_siblings() -> None:
    violations = find_tracked_runtime_violations(
        [*SIBLING_PATHS, "data/generated/.gitkeep"]
    )

    assert violations == sorted(SIBLING_PATHS)


def test_final_validation_still_allows_unrelated_data_paths() -> None:
    assert find_tracked_runtime_violations(
        ["data/generated/.gitkeep", "data/generator_notes.md", "docs/data_sources.md"]
    ) == []


def test_workflow_guard_matches_generated_siblings() -> None:
    pattern = _workflow_guard_pattern()

    for path in (*SIBLING_PATHS, "data/generated/documents.jsonl"):
        assert pattern.search(path), path
    assert not pattern.search("docs/data_sources.md")

"""Source contract inventory for AI-Decision-Intelligence-Layer.

This module defines the expected source-contract files only.
It does not claim that any upstream source is currently online.
Runtime availability must be verified separately.
"""

from pathlib import Path
from typing import Final

SOURCE_PROJECTS: Final[tuple[str, ...]] = (
    "project1",
    "project2",
    "project3",
    "project4",
)

CONTRACT_FILES: Final[tuple[str, ...]] = (
    "contracts/project1_sources.yaml",
    "contracts/project2_project3_sources.yaml",
    "contracts/project4_sources.yaml",
)

DOCUMENTATION_FILES: Final[tuple[str, ...]] = (
    "docs/data_sources.md",
)


def expected_contract_paths(repo_root: Path | None = None) -> tuple[Path, ...]:
    """Return expected source-contract paths for the upstream repositories."""
    root = repo_root or Path.cwd()
    return tuple(root / contract_file for contract_file in CONTRACT_FILES)


def missing_contract_paths(repo_root: Path | None = None) -> tuple[Path, ...]:
    """Return expected source-contract paths that do not exist yet."""
    return tuple(path for path in expected_contract_paths(repo_root) if not path.exists())

"""Metadata storage interface for AI-Decision-Intelligence-Layer.

This module defines the contract for metadata persistence without opening
database connections at import time.
"""

from __future__ import annotations

from pathlib import Path


class MetadataStore:
    """Base metadata store contract.

    Concrete implementations may use PostgreSQL, JSONL, or another local-first
    backend. This class intentionally does not connect to any database.
    """

    def healthcheck(self) -> bool:
        """Return whether the metadata store is reachable."""
        raise NotImplementedError


def get_sql_schema_paths(sql_dir: Path = Path("sql")) -> tuple[Path, Path]:
    """Return the expected metadata schema and index SQL file paths."""
    return (
        sql_dir / "001_metadata_schema.sql",
        sql_dir / "002_indexes.sql",
    )

"""Crash-safe file replacement helpers.

A file is replaced by writing a complete temporary file next to it, flushing it
to disk, and renaming it over the target. A reader therefore sees the old file
or the new file, never a partly written one.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

# Test seam. Tests set this to raise at a named step to simulate a crash.
# Production code never sets it.
_checkpoint_hook: Callable[[str], None] | None = None


def checkpoint(step: str) -> None:
    """Mark a point between two disk operations."""
    if _checkpoint_hook is not None:
        _checkpoint_hook(step)


def fsync_directory(directory: Path) -> None:
    """Flush a directory entry change, such as a rename, to disk."""
    descriptor = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def atomic_write_bytes(path: Path, data: bytes, *, label: str | None = None) -> None:
    """Replace path with data so that readers never see a partial file."""
    name = label or path.name
    temporary_path = path.with_name(f".{path.name}.tmp")

    checkpoint(f"{name}:before")
    with temporary_path.open("wb") as file:
        file.write(data)
        file.flush()
        os.fsync(file.fileno())
    checkpoint(f"{name}:written")
    os.replace(temporary_path, path)
    fsync_directory(path.parent)
    checkpoint(f"{name}:done")

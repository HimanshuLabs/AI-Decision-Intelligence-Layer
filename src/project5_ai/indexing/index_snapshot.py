"""Atomic, verifiable snapshots of the local vector index.

Layout. The index directory holds vectors.npy, documents.jsonl, and
manifest.json. That layout is unchanged.

Write protocol. A writer stages complete new copies beside the live files
(vectors.npy.next, documents.jsonl.next) and then stages manifest.json.next,
which records the SHA-256 of both data files. Creating manifest.json.next is the
commit point. The writer then renames the three staged files over the live ones.

Read rule. A reader accepts manifest.json when the live data files match its
hashes. Otherwise it accepts manifest.json.next when each data file matches that
manifest under its live or its staged name. Otherwise it refuses to read. During
a write, and after a crash at any point, one of the two rules always yields a
complete index: the previous one up to the first rename, the new one after it.

Readers never write, so they work on a read-only mount. Only writers take the
lock, and the lock file lives beside the index directory, not inside it.

numpy is imported only inside the functions that write or load vectors, so
resolving and verifying a snapshot by hash works without it.
"""

from __future__ import annotations

import fcntl
import hashlib
import io
import json
import os
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from project5_ai.atomic_files import atomic_write_bytes, checkpoint, fsync_directory

if TYPE_CHECKING:
    import numpy as np

MANIFEST_FILENAME = "manifest.json"
VECTORS_FILENAME = "vectors.npy"
DOCUMENTS_FILENAME = "documents.jsonl"
STAGED_SUFFIX = ".next"
MANIFEST_VERSION = 2
DATA_FILES = (("vectors", VECTORS_FILENAME), ("documents", DOCUMENTS_FILENAME))


class IndexSnapshotError(ValueError):
    """The index files on disk do not form one complete snapshot."""


class IndexWriterBusyError(RuntimeError):
    """Another process is writing the same index."""


@dataclass(frozen=True, slots=True)
class ResolvedIndexSnapshot:
    """The manifest and data files that together form one complete index."""

    manifest_path: Path
    manifest: dict[str, Any]
    vectors_path: Path
    documents_path: Path
    verified: bool
    staged: bool


@dataclass(frozen=True, slots=True, eq=False)
class LoadedIndexSnapshot:
    """One complete index read into memory."""

    manifest: dict[str, Any]
    vectors: np.ndarray | None
    documents: list[dict[str, Any]]
    verified: bool


def sha256_bytes(data: bytes) -> str:
    """Return the SHA-256 hex digest of bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_manifest(path: Path) -> dict[str, Any] | None:
    """Return a manifest object, or None when the file does not exist."""
    if not path.exists():
        return None

    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON file must contain an object: {path}")
    return payload


def manifest_has_hashes(manifest: Mapping[str, Any]) -> bool:
    """Return True when a manifest records the hash of both data files."""
    hashes = manifest.get("files_sha256")
    return isinstance(hashes, dict) and all(
        isinstance(hashes.get(key), str) for key, _filename in DATA_FILES
    )


def _read_staged_manifest(index_dir: Path) -> dict[str, Any] | None:
    try:
        manifest = read_manifest(index_dir / (MANIFEST_FILENAME + STAGED_SUFFIX))
    except (OSError, ValueError):
        return None
    if manifest is None or not manifest_has_hashes(manifest):
        return None
    return manifest


def snapshot_requires_verification(index_dir: Path) -> bool:
    """Return True when the index was written with hashes or has a staged write."""
    if (index_dir / (MANIFEST_FILENAME + STAGED_SUFFIX)).exists():
        return True
    try:
        manifest = read_manifest(index_dir / MANIFEST_FILENAME)
    except (OSError, ValueError):
        return False
    return manifest is not None and manifest_has_hashes(manifest)


def _matching_paths(
    index_dir: Path,
    manifest: Mapping[str, Any],
    *,
    allow_staged: bool,
) -> dict[str, Path] | None:
    """Return the data files whose content matches the manifest hashes."""
    paths: dict[str, Path] = {}

    for key, filename in DATA_FILES:
        expected = manifest["files_sha256"][key]
        candidates = [index_dir / filename]
        if allow_staged:
            candidates.append(index_dir / (filename + STAGED_SUFFIX))

        match = None
        for candidate in candidates:
            try:
                if sha256_file(candidate) == expected:
                    match = candidate
                    break
            except OSError:
                continue
        if match is None:
            return None
        paths[key] = match

    return paths


def _legacy_paths(
    index_dir: Path,
    manifest: Mapping[str, Any],
    *,
    require_vectors: bool,
) -> dict[str, Path]:
    """Return the data files named by a manifest that records no hashes."""
    files = manifest.get("files")
    if not isinstance(files, dict):
        raise ValueError("manifest missing files object.")

    paths: dict[str, Path] = {}
    for key, _filename in DATA_FILES:
        if key == "vectors" and not require_vectors:
            continue
        name = files.get(key)
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"manifest missing files.{key}.")
        path = index_dir / name
        if not path.exists():
            raise FileNotFoundError(f"missing vector index file: {path}")
        paths[key] = path

    paths.setdefault("vectors", index_dir / VECTORS_FILENAME)
    return paths


def resolve_index_snapshot(
    index_dir: Path,
    *,
    require_vectors: bool = True,
) -> ResolvedIndexSnapshot | None:
    """Return the complete index on disk, or None when there is no index.

    Raises IndexSnapshotError when files exist but do not form a complete index.
    """
    manifest_path = index_dir / MANIFEST_FILENAME
    manifest = read_manifest(manifest_path)
    staged_manifest = _read_staged_manifest(index_dir)

    if manifest is None and staged_manifest is None:
        return None

    if manifest is not None and manifest_has_hashes(manifest):
        paths = _matching_paths(index_dir, manifest, allow_staged=False)
        if paths is not None:
            return ResolvedIndexSnapshot(
                manifest_path=manifest_path,
                manifest=manifest,
                vectors_path=paths["vectors"],
                documents_path=paths["documents"],
                verified=True,
                staged=False,
            )
    elif manifest is not None and staged_manifest is None:
        paths = _legacy_paths(index_dir, manifest, require_vectors=require_vectors)
        return ResolvedIndexSnapshot(
            manifest_path=manifest_path,
            manifest=manifest,
            vectors_path=paths["vectors"],
            documents_path=paths["documents"],
            verified=False,
            staged=False,
        )

    if staged_manifest is not None:
        paths = _matching_paths(index_dir, staged_manifest, allow_staged=True)
        if paths is not None:
            return ResolvedIndexSnapshot(
                manifest_path=index_dir / (MANIFEST_FILENAME + STAGED_SUFFIX),
                manifest=staged_manifest,
                vectors_path=paths["vectors"],
                documents_path=paths["documents"],
                verified=True,
                staged=True,
            )

    raise IndexSnapshotError(
        f"vector index at {index_dir} is inconsistent: its data files do not match "
        "the manifest. Refusing to read it. Rebuild it by removing the index and state "
        "directories and running the full pipeline."
    )


def parse_documents(data: bytes) -> list[dict[str, Any]]:
    """Parse the documents file content into a list of objects."""
    documents: list[dict[str, Any]] = []

    for line_number, line in enumerate(data.decode("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        payload = json.loads(line)
        if not isinstance(payload, dict):
            raise ValueError(f"document line {line_number} must contain an object.")
        documents.append(payload)

    return documents


def load_index_snapshot(
    index_dir: Path,
    *,
    require_vectors: bool = True,
    attempts: int = 5,
    retry_delay_seconds: float = 0.05,
) -> LoadedIndexSnapshot | None:
    """Read one complete index into memory, or return None when there is none.

    The bytes that are parsed are the bytes that were verified. A writer that
    renames files during the read is handled by trying again.
    """
    for attempt in range(attempts):
        last_attempt = attempt == attempts - 1
        try:
            resolved = resolve_index_snapshot(index_dir, require_vectors=require_vectors)
        except IndexSnapshotError:
            if last_attempt:
                raise
            time.sleep(retry_delay_seconds)
            continue

        if resolved is None:
            return None

        need_vectors = require_vectors or resolved.verified
        try:
            documents_bytes = resolved.documents_path.read_bytes()
            vectors_bytes = resolved.vectors_path.read_bytes() if need_vectors else None
        except FileNotFoundError:
            if not resolved.verified or last_attempt:
                raise
            time.sleep(retry_delay_seconds)
            continue

        if resolved.verified:
            hashes = resolved.manifest["files_sha256"]
            unchanged = sha256_bytes(documents_bytes) == hashes["documents"] and (
                vectors_bytes is not None and sha256_bytes(vectors_bytes) == hashes["vectors"]
            )
            if not unchanged:
                if last_attempt:
                    raise IndexSnapshotError(
                        f"vector index at {index_dir} kept changing while it was read."
                    )
                time.sleep(retry_delay_seconds)
                continue

        vectors = None
        if vectors_bytes is not None:
            import numpy as np

            vectors = np.load(io.BytesIO(vectors_bytes), allow_pickle=False)

        return LoadedIndexSnapshot(
            manifest=resolved.manifest,
            vectors=vectors,
            documents=parse_documents(documents_bytes),
            verified=resolved.verified,
        )

    return None


def discard_staged_files(index_dir: Path) -> int:
    """Remove staged and temporary files. Return how many were removed."""
    removed = 0
    if not index_dir.is_dir():
        return removed

    for path in sorted(index_dir.iterdir()):
        if path.name.endswith(STAGED_SUFFIX) or (
            path.name.startswith(".") and path.name.endswith(".tmp")
        ):
            path.unlink()
            removed += 1

    return removed


def promote_staged_snapshot(index_dir: Path) -> None:
    """Rename the staged files over the live ones, manifest last."""
    for filename in (VECTORS_FILENAME, DOCUMENTS_FILENAME, MANIFEST_FILENAME):
        staged_path = index_dir / (filename + STAGED_SUFFIX)
        if not staged_path.exists():
            continue
        checkpoint(f"promote:{filename}:before")
        os.replace(staged_path, index_dir / filename)
        fsync_directory(index_dir)
        checkpoint(f"promote:{filename}:done")


def recover_index_snapshot(index_dir: Path) -> str | None:
    """Finish or undo an interrupted write. Call only while holding the lock.

    Returns "completed" when a committed write was finished, "discarded" when
    files from an uncommitted write were removed, and None when nothing was left.
    """
    if not index_dir.is_dir():
        return None

    staged_manifest = _read_staged_manifest(index_dir)
    if staged_manifest is not None and (
        _matching_paths(index_dir, staged_manifest, allow_staged=True) is not None
    ):
        promote_staged_snapshot(index_dir)
        discard_staged_files(index_dir)
        return "completed"

    return "discarded" if discard_staged_files(index_dir) else None


def write_index_snapshot(
    index_dir: Path,
    *,
    vectors: np.ndarray,
    document_lines: Sequence[str],
    manifest: Mapping[str, Any],
) -> dict[str, Any]:
    """Write one complete index. Call only while holding the lock.

    The manifest must record embedding_model and embedding_model_version. It
    gains manifest_version, files, files_sha256, and files_bytes. Returns it.
    """
    import numpy as np

    for required_field in ("embedding_model", "embedding_model_version"):
        value = manifest.get(required_field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"index manifest must record {required_field}.")

    index_dir.mkdir(parents=True, exist_ok=True)
    discard_staged_files(index_dir)

    vectors_buffer = io.BytesIO()
    np.save(vectors_buffer, vectors, allow_pickle=False)
    payloads = {
        "vectors": vectors_buffer.getvalue(),
        "documents": "".join(document_lines).encode("utf-8"),
    }

    full_manifest = dict(manifest)
    full_manifest["manifest_version"] = MANIFEST_VERSION
    full_manifest["files"] = {key: filename for key, filename in DATA_FILES}
    full_manifest["files_sha256"] = {key: sha256_bytes(payloads[key]) for key, _name in DATA_FILES}
    full_manifest["files_bytes"] = {key: len(payloads[key]) for key, _name in DATA_FILES}

    for key, filename in DATA_FILES:
        atomic_write_bytes(
            index_dir / (filename + STAGED_SUFFIX),
            payloads[key],
            label=f"stage:{filename}",
        )

    atomic_write_bytes(
        index_dir / (MANIFEST_FILENAME + STAGED_SUFFIX),
        (json.dumps(full_manifest, indent=2, sort_keys=True) + "\n").encode("utf-8"),
        label=f"stage:{MANIFEST_FILENAME}",
    )

    promote_staged_snapshot(index_dir)
    return full_manifest


@contextmanager
def index_writer_lock(index_dir: Path) -> Iterator[Path]:
    """Hold the exclusive writer lock for one index directory.

    The lock file is a sibling of the index directory, so the index directory
    itself can be mounted read-only for readers. The lock is released when the
    process exits, however it exits.
    """
    resolved_dir = index_dir.resolve()
    lock_path = resolved_dir.parent / f".{resolved_dir.name}.writer.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)

    with lock_path.open("a+") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise IndexWriterBusyError(
                f"another index writer is running for {index_dir} (lock file {lock_path}). "
                "Nothing was changed. Wait for it to finish, then run again."
            ) from exc
        yield lock_path

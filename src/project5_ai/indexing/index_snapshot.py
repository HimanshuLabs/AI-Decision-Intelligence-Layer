"""Atomic, verifiable snapshots of the local vector index.

Layout. The index directory holds vectors.npy, documents.jsonl,
term_statistics.json and manifest.json. An index written before the term
statistics were stored has no term_statistics.json and its manifest names
none; it is read as before.

Write protocol. A writer stages complete new copies beside the live files
(vectors.npy.next, documents.jsonl.next, term_statistics.json.next) and then
stages manifest.json.next, which records the SHA-256 of every data file.
Creating manifest.json.next is the commit point. The writer then renames the
staged files over the live ones, the manifest last.

Term statistics. term_statistics.json holds, for the documents of the same
snapshot, how many of them have a text and in how many of them each term
occurs. The writer counts them from the documents it writes, so they always
equal a fresh count. They are verified by hash like the other data files: a
manifest that names them and a file that does not match make the index
inconsistent. A reader uses them only from a verified snapshot.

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
TERM_STATISTICS_KEY = "term_statistics"
TERM_STATISTICS_FILENAME = "term_statistics.json"
TERM_STATISTICS_FORMAT_VERSION = 1
# Data files a manifest may name. A manifest written before they existed does
# not name them, and the index is complete without them.
OPTIONAL_DATA_FILES = ((TERM_STATISTICS_KEY, TERM_STATISTICS_FILENAME),)


class IndexSnapshotError(ValueError):
    """The index files on disk do not form one complete snapshot."""


class IndexWriterBusyError(RuntimeError):
    """Another process is writing the same index."""


@dataclass(frozen=True, slots=True)
class StoredTermStatistics:
    """The term statistics of one snapshot, as the index build counted them."""

    term_rule: str
    document_count: int
    document_frequency: dict[str, int]


@dataclass(frozen=True, slots=True)
class ResolvedIndexSnapshot:
    """The manifest and data files that together form one complete index."""

    manifest_path: Path
    manifest: dict[str, Any]
    vectors_path: Path
    documents_path: Path
    verified: bool
    staged: bool
    term_statistics_path: Path | None = None


@dataclass(frozen=True, slots=True, eq=False)
class LoadedIndexSnapshot:
    """One complete index read into memory."""

    manifest: dict[str, Any]
    vectors: np.ndarray | None
    documents: list[dict[str, Any]]
    verified: bool
    term_statistics: StoredTermStatistics | None = None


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


def manifest_data_files(manifest: Mapping[str, Any]) -> tuple[tuple[str, str], ...]:
    """Return the data files a manifest with hashes records: the two required ones
    and each optional one it names."""
    hashes = manifest.get("files_sha256")
    named = hashes if isinstance(hashes, dict) else {}
    return DATA_FILES + tuple(entry for entry in OPTIONAL_DATA_FILES if entry[0] in named)


def term_statistics_bytes(
    *, term_rule: str, document_count: int, document_frequency: Mapping[str, int]
) -> bytes:
    """Return the content of the term statistics file. The same counts give the same bytes."""
    payload = {
        "format_version": TERM_STATISTICS_FORMAT_VERSION,
        "term_rule": term_rule,
        "document_count": document_count,
        "document_frequency": {
            term: document_frequency[term] for term in sorted(document_frequency)
        },
    }
    return (json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def parse_term_statistics(data: bytes) -> StoredTermStatistics:
    """Parse the content of the term statistics file. Raises ValueError when it is malformed."""
    payload = json.loads(data.decode("utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("term statistics must be an object.")
    if payload.get("format_version") != TERM_STATISTICS_FORMAT_VERSION:
        raise ValueError("term statistics have an unknown format_version.")
    term_rule = payload.get("term_rule")
    count = payload.get("document_count")
    frequency = payload.get("document_frequency")
    if not isinstance(term_rule, str) or not term_rule:
        raise ValueError("term statistics must record term_rule.")
    if not isinstance(count, int) or isinstance(count, bool) or count < 0:
        raise ValueError("term statistics document_count must be a non-negative integer.")
    if not isinstance(frequency, dict) or not all(
        isinstance(value, int) and not isinstance(value, bool) and 0 < value <= count
        for value in frequency.values()
    ):
        raise ValueError(
            "term statistics document_frequency must map each term to a count "
            "between 1 and document_count."
        )
    return StoredTermStatistics(
        term_rule=term_rule, document_count=count, document_frequency=frequency
    )


def read_term_statistics(index_dir: Path, data: bytes) -> StoredTermStatistics:
    """Parse term statistics whose bytes match the manifest.

    Raises IndexSnapshotError when they cannot be parsed: the manifest vouches
    for a file no reader can use, so the index is inconsistent. The search and
    the status path both read the statistics through this function.
    """
    try:
        return parse_term_statistics(data)
    except ValueError as exc:
        raise IndexSnapshotError(
            f"vector index at {index_dir} is inconsistent: its term statistics "
            f"match the manifest but cannot be read ({exc}). Refusing to read it. "
            "Rebuild it by removing the index and state directories and running "
            "the full pipeline."
        ) from exc


def check_term_statistics(index_dir: Path, resolved: ResolvedIndexSnapshot) -> None:
    """Raise IndexSnapshotError when a resolved snapshot names term statistics
    that cannot be parsed. A snapshot that names none passes."""
    if resolved.term_statistics_path is not None:
        read_term_statistics(index_dir, resolved.term_statistics_path.read_bytes())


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

    for key, filename in manifest_data_files(manifest):
        expected = manifest["files_sha256"][key]
        if not isinstance(expected, str):
            return None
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
                term_statistics_path=paths.get(TERM_STATISTICS_KEY),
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
                term_statistics_path=paths.get(TERM_STATISTICS_KEY),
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
            statistics_bytes = (
                resolved.term_statistics_path.read_bytes()
                if resolved.term_statistics_path is not None
                else None
            )
        except FileNotFoundError:
            if not resolved.verified or last_attempt:
                raise
            time.sleep(retry_delay_seconds)
            continue

        if resolved.verified:
            hashes = resolved.manifest["files_sha256"]
            unchanged = (
                sha256_bytes(documents_bytes) == hashes["documents"]
                and vectors_bytes is not None
                and sha256_bytes(vectors_bytes) == hashes["vectors"]
                and (
                    statistics_bytes is None
                    or sha256_bytes(statistics_bytes) == hashes[TERM_STATISTICS_KEY]
                )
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

        term_statistics = (
            read_term_statistics(index_dir, statistics_bytes)
            if statistics_bytes is not None
            else None
        )

        return LoadedIndexSnapshot(
            manifest=resolved.manifest,
            vectors=vectors,
            documents=parse_documents(documents_bytes),
            verified=resolved.verified,
            term_statistics=term_statistics,
        )

    return None


def load_verified_term_statistics(index_dir: Path) -> StoredTermStatistics | None:
    """Return the term statistics of a snapshot verified by hash, or None.

    None when there is no index, when it is not verified by hash or names no
    term statistics, when the bytes read do not match the manifest, or when
    anything cannot be read or parsed. The bytes that are parsed are the bytes
    whose hash matches. It never raises: it serves a caller that only shows
    what the statistics say, such as the refusal hint of POST /answer, and does
    without them.
    """
    try:
        resolved = resolve_index_snapshot(index_dir, require_vectors=False)
        if resolved is None or not resolved.verified or resolved.term_statistics_path is None:
            return None
        data = resolved.term_statistics_path.read_bytes()
        if sha256_bytes(data) != resolved.manifest["files_sha256"][TERM_STATISTICS_KEY]:
            return None
        return read_term_statistics(index_dir, data)
    except (OSError, ValueError, KeyError, TypeError):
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
    for filename in (
        VECTORS_FILENAME,
        DOCUMENTS_FILENAME,
        TERM_STATISTICS_FILENAME,
        MANIFEST_FILENAME,
    ):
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

    The term statistics are counted here, from the documents that are written,
    with the same selection of texts a search without stored statistics uses.
    """
    import numpy as np

    from project5_ai.retrieval.coverage import TERM_RULE_VERSION, CorpusTermStatistics

    for required_field in ("embedding_model", "embedding_model_version"):
        value = manifest.get(required_field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"index manifest must record {required_field}.")

    index_dir.mkdir(parents=True, exist_ok=True)
    discard_staged_files(index_dir)

    vectors_buffer = io.BytesIO()
    np.save(vectors_buffer, vectors, allow_pickle=False)
    documents_payload = "".join(document_lines).encode("utf-8")
    counted = CorpusTermStatistics.from_texts(
        document["text"]
        for document in parse_documents(documents_payload)
        if isinstance(document.get("text"), str)
    )
    payloads = {
        "vectors": vectors_buffer.getvalue(),
        "documents": documents_payload,
        TERM_STATISTICS_KEY: term_statistics_bytes(
            term_rule=TERM_RULE_VERSION,
            document_count=counted.document_count,
            document_frequency=counted.document_frequency,
        ),
    }
    written_files = DATA_FILES + OPTIONAL_DATA_FILES

    full_manifest = dict(manifest)
    full_manifest["manifest_version"] = MANIFEST_VERSION
    full_manifest["files"] = {key: filename for key, filename in written_files}
    full_manifest["files_sha256"] = {
        key: sha256_bytes(payloads[key]) for key, _name in written_files
    }
    full_manifest["files_bytes"] = {key: len(payloads[key]) for key, _name in written_files}

    for key, filename in written_files:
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

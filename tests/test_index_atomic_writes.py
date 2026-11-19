"""Tests for atomic index writes, reader-side verification, and the writer lock.

A reader must see the complete previous index or the complete new one, never a
mixture. A crash at any write point must leave such an index behind, and the
next run must reach the same result as an uninterrupted run.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

import project5_ai.atomic_files as atomic_files
from project5_ai.alerts.observations import build_index_age_observation_snapshot
from project5_ai.api.app import build_index_status, build_index_summary
from project5_ai.api.schemas import DocumentSearchRequest
from project5_ai.api.search_service import build_search_command, run_search_command
from project5_ai.indexing.index_snapshot import (
    IndexSnapshotError,
    LoadedIndexSnapshot,
    StoredTermStatistics,
    check_term_statistics,
    index_writer_lock,
    load_index_snapshot,
    parse_term_statistics,
    recover_index_snapshot,
    resolve_index_snapshot,
    sha256_bytes,
    sha256_file,
    term_statistics_bytes,
)
from project5_ai.indexing.indexer import reconcile_state_with_index
from project5_ai.indexing.watermarks import FileWatermarkStore
from project5_ai.retrieval.coverage import (
    TERM_RULE_VERSION,
    CorpusTermStatistics,
    text_terms,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
EVENTS_KEY = "project1.local_file.events_sample"
LIVE_FILES = ["documents.jsonl", "manifest.json", "term_statistics.json", "vectors.npy"]

WRITE_POINTS = (
    "stage:vectors.npy:before",
    "stage:vectors.npy:written",
    "stage:vectors.npy:done",
    "stage:documents.jsonl:before",
    "stage:documents.jsonl:written",
    "stage:documents.jsonl:done",
    "stage:term_statistics.json:before",
    "stage:term_statistics.json:written",
    "stage:term_statistics.json:done",
    "stage:manifest.json:before",
    "stage:manifest.json:written",
    "stage:manifest.json:done",
    "promote:vectors.npy:before",
    "promote:vectors.npy:done",
    "promote:documents.jsonl:before",
    "promote:documents.jsonl:done",
    "promote:term_statistics.json:before",
    "promote:term_statistics.json:done",
    "promote:manifest.json:before",
    "promote:manifest.json:done",
    "state:watermarks.json:before",
    "state:watermarks.json:written",
    "state:watermarks.json:done",
)
FIRST_POINT_THAT_SHOWS_THE_NEW_INDEX = "promote:vectors.npy:done"


class SimulatedCrash(BaseException):
    """Raised at a write point. Not an Exception, so no handler cleans up."""


def load_index_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "incremental_index_for_atomic_tests",
        REPO_ROOT / "scripts" / "incremental_index.py",
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


INDEX_SCRIPT = load_index_script()


def chunk_id(record_id: str) -> str:
    return f"chunk_ragdoc_events_sample_{record_id}_0000"


def build_chunk(record_id: str, word: str, *, version: str = "v1") -> dict[str, Any]:
    text = f"Record about {word} from the events source"
    return {
        "chunk_id": chunk_id(record_id),
        "chunk_hash": f"chunk-hash-{record_id}-{version}",
        "text": text,
        "word_count": len(text.split()),
        "metadata": {
            "source_project": "project1",
            "source_system": "local_file",
            "source_entity": "events_sample",
            "source_record_id": record_id,
            "source_document_hash": f"source-hash-{record_id}-{version}",
            "event_timestamp": "2026-06-17T08:30:00+00:00",
            "ingestion_timestamp": "2026-06-17T12:30:00+00:00",
            "schema_version": "source_schema_v001",
            "domain_tag": "streaming_events",
        },
    }


ALPHA = build_chunk("evt_001", "alpha")
BRAVO = build_chunk("evt_002", "bravo")
BRAVO_CHANGED = build_chunk("evt_002", "bravado", version="v2")
CHARLIE = build_chunk("evt_003", "charlie")
OLD_INPUT = [ALPHA, BRAVO]
NEW_INPUT = [ALPHA, BRAVO_CHANGED, CHARLIE]


@dataclass(frozen=True)
class Workspace:
    """A temporary repository root with an index, a state directory, and a chunks file."""

    root: Path

    @property
    def chunks_path(self) -> Path:
        return self.root / "chunks.jsonl"

    @property
    def index_dir(self) -> Path:
        return self.root / "data" / "generated" / "vector_index"

    @property
    def state_dir(self) -> Path:
        return self.root / "data" / "generated" / "state"

    def write_chunks(self, chunks: list[dict[str, Any]]) -> None:
        self.chunks_path.write_text(
            "".join(json.dumps(chunk, sort_keys=True) + "\n" for chunk in chunks),
            encoding="utf-8",
        )

    def index_arguments(self, *options: str) -> list[str]:
        return [
            "scripts/incremental_index.py",
            "--chunks",
            str(self.chunks_path),
            "--index-dir",
            str(self.index_dir),
            "--state-dir",
            str(self.state_dir),
            *options,
        ]

    def run_index(self, *options: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, *self.index_arguments(*options)],
            cwd=REPO_ROOT,
            check=False,
            capture_output=True,
            text=True,
        )

    def must_index(self, chunks: list[dict[str, Any]], *options: str) -> str:
        self.write_chunks(chunks)
        result = self.run_index(*options)
        assert result.returncode == 0, result.stderr
        return result.stdout.strip()

    def search(self, word: str, mode: str = "keyword") -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                sys.executable,
                "scripts/search_vector_index.py",
                "--index-dir",
                str(self.index_dir),
                "--query",
                word,
                "--mode",
                mode,
            ],
            cwd=REPO_ROOT,
            check=False,
            capture_output=True,
            text=True,
        )

    def manifest(self) -> dict[str, Any]:
        return json.loads((self.index_dir / "manifest.json").read_text(encoding="utf-8"))

    def state(self) -> dict[str, Any]:
        return json.loads((self.state_dir / "watermarks.json").read_text(encoding="utf-8"))

    def state_chunk_hashes(self) -> dict[str, str]:
        return {
            document_id: document["chunk_hash"]
            for document_id, document in self.state()["documents"].items()
        }

    def index_file_names(self) -> list[str]:
        return sorted(path.name for path in self.index_dir.iterdir())

    def snapshot(self) -> dict[str, bytes]:
        files = sorted(self.index_dir.glob("*")) + sorted(self.state_dir.glob("*"))
        return {str(path.relative_to(self.root)): path.read_bytes() for path in files}

    def tear(self) -> None:
        """Change one byte of the vectors file, as a torn or corrupt write would."""
        vectors_path = self.index_dir / "vectors.npy"
        data = bytearray(vectors_path.read_bytes())
        data[-1] ^= 0xFF
        vectors_path.write_bytes(bytes(data))

    def vector_index_status(self) -> dict[str, Any]:
        result = subprocess.run(
            [sys.executable, "scripts/check_pipeline_status.py", "--repo-root", str(self.root)],
            cwd=REPO_ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        artifacts = json.loads(result.stdout)["artifacts"]
        return next(item for item in artifacts if item["name"] == "vector_index")


@pytest.fixture
def workspace(tmp_path: Path) -> Workspace:
    return Workspace(root=tmp_path)


@pytest.fixture(scope="module")
def uninterrupted(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """The result of indexing the old input and then the new input with no crash."""
    reference = Workspace(root=tmp_path_factory.mktemp("uninterrupted"))
    reference.must_index(OLD_INPUT)
    reference.must_index(NEW_INPUT)
    return {
        "documents": (reference.index_dir / "documents.jsonl").read_bytes(),
        "vectors": (reference.index_dir / "vectors.npy").read_bytes(),
        "files_sha256": reference.manifest()["files_sha256"],
        "state_chunk_hashes": reference.state_chunk_hashes(),
        "high_watermarks": reference.state()["high_watermarks"],
    }


@pytest.mark.parametrize("crash_point", WRITE_POINTS)
def test_crash_at_every_write_point_leaves_a_complete_index_and_recovers(
    crash_point: str,
    workspace: Workspace,
    uninterrupted: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace.must_index(OLD_INPUT)
    workspace.write_chunks(NEW_INPUT)
    monkeypatch.setattr(sys, "argv", workspace.index_arguments())

    def crash_at_the_chosen_point(step: str) -> None:
        if step == crash_point:
            raise SimulatedCrash(step)

    monkeypatch.setattr(atomic_files, "_checkpoint_hook", crash_at_the_chosen_point)
    with pytest.raises(SimulatedCrash):
        INDEX_SCRIPT.run()
    monkeypatch.setattr(atomic_files, "_checkpoint_hook", None)

    shows_new_index = WRITE_POINTS.index(crash_point) >= WRITE_POINTS.index(
        FIRST_POINT_THAT_SHOWS_THE_NEW_INDEX
    )
    expected_input = NEW_INPUT if shows_new_index else OLD_INPUT

    snapshot = load_index_snapshot(workspace.index_dir)
    assert snapshot is not None
    assert snapshot.verified
    assert snapshot.vectors is not None
    assert [document["document_id"] for document in snapshot.documents] == [
        chunk["chunk_id"] for chunk in expected_input
    ]
    assert [document["text"] for document in snapshot.documents] == [
        chunk["text"] for chunk in expected_input
    ]
    assert snapshot.vectors.shape[0] == len(expected_input)
    assert snapshot.manifest["vector_count"] == len(expected_input)

    search = workspace.search("charlie")
    assert search.returncode == 0, search.stderr
    assert (CHARLIE["chunk_id"] in search.stdout) is shows_new_index
    assert workspace.vector_index_status()["status"] == "ok"

    assert INDEX_SCRIPT.run() == 0

    assert workspace.index_file_names() == LIVE_FILES
    assert (workspace.index_dir / "documents.jsonl").read_bytes() == uninterrupted["documents"]
    assert (workspace.index_dir / "vectors.npy").read_bytes() == uninterrupted["vectors"]
    assert workspace.manifest()["files_sha256"] == uninterrupted["files_sha256"]
    assert workspace.state_chunk_hashes() == uninterrupted["state_chunk_hashes"]
    assert workspace.state()["high_watermarks"] == uninterrupted["high_watermarks"]


@pytest.mark.parametrize("mode", ("keyword", "vector", "hybrid"))
def test_torn_index_is_refused_by_search(mode: str, workspace: Workspace) -> None:
    workspace.must_index(OLD_INPUT)
    assert workspace.search("alpha", mode).returncode == 0

    workspace.tear()
    result = workspace.search("alpha", mode)

    assert result.returncode == 4
    assert result.stdout == ""
    assert "is inconsistent" in result.stderr
    assert "Refusing to read it" in result.stderr


def test_torn_index_is_refused_by_the_api_path(workspace: Workspace) -> None:
    workspace.must_index(OLD_INPUT)
    assert build_index_status(index_path=workspace.index_dir).status == "ok"
    assert build_index_summary(index_path=workspace.index_dir).vector_count == 2

    workspace.tear()

    command = build_search_command(
        request=DocumentSearchRequest(query="alpha", mode="keyword"),
        index_path=workspace.index_dir,
        search_script=REPO_ROOT / "scripts" / "search_vector_index.py",
    )
    result = run_search_command(command, 60.0)
    status = build_index_status(index_path=workspace.index_dir)
    summary = build_index_summary(index_path=workspace.index_dir)

    assert result.returncode == 4
    assert "is inconsistent" in result.stderr
    assert status.status == "error"
    assert status.document_count == 0
    assert summary.status == "error"


def test_torn_index_is_reported_by_the_status_check_and_the_alert_reader(
    workspace: Workspace,
) -> None:
    workspace.must_index(OLD_INPUT)
    manifest_path = workspace.index_dir / "manifest.json"
    assert workspace.vector_index_status()["status"] == "ok"
    assert build_index_age_observation_snapshot(manifest_path).details["vector_count"] == 2

    workspace.tear()

    status = workspace.vector_index_status()
    assert status["status"] == "invalid"
    assert "inconsistent vector index" in status["error"]
    with pytest.raises(ValueError, match="is inconsistent"):
        build_index_age_observation_snapshot(manifest_path)


def test_resolving_and_verifying_a_snapshot_does_not_import_numpy(
    workspace: Workspace,
) -> None:
    workspace.must_index(OLD_INPUT)
    program = (
        "import sys\n"
        "from pathlib import Path\n"
        "from project5_ai.indexing.index_snapshot import (\n"
        "    IndexSnapshotError,\n"
        "    resolve_index_snapshot,\n"
        "    snapshot_requires_verification,\n"
        ")\n"
        "index_dir = Path(sys.argv[1])\n"
        "assert snapshot_requires_verification(index_dir)\n"
        "resolved = resolve_index_snapshot(index_dir)\n"
        "assert resolved is not None and resolved.verified\n"
        "vectors_path = index_dir / 'vectors.npy'\n"
        "data = bytearray(vectors_path.read_bytes())\n"
        "data[-1] ^= 0xFF\n"
        "vectors_path.write_bytes(bytes(data))\n"
        "try:\n"
        "    resolve_index_snapshot(index_dir)\n"
        "except IndexSnapshotError:\n"
        "    refused = True\n"
        "else:\n"
        "    refused = False\n"
        "assert refused\n"
        "assert 'numpy' not in sys.modules, 'numpy was imported'\n"
        "print('verified without numpy')\n"
    )

    result = subprocess.run(
        [sys.executable, "-c", program, str(workspace.index_dir)],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "verified without numpy"


def test_second_concurrent_writer_is_refused_and_changes_nothing(workspace: Workspace) -> None:
    workspace.must_index(OLD_INPUT)
    before = workspace.snapshot()
    workspace.write_chunks(NEW_INPUT)

    with index_writer_lock(workspace.index_dir):
        refused = workspace.run_index()

    assert refused.returncode == 1
    assert "another index writer is running" in refused.stderr
    assert "Nothing was changed" in refused.stderr
    assert workspace.snapshot() == before

    accepted = workspace.run_index()

    assert accepted.returncode == 0, accepted.stderr
    assert "requested=3 upserted=2 skipped=1" in accepted.stdout


def test_state_without_index_files_rebuilds_the_index(workspace: Workspace) -> None:
    workspace.must_index(OLD_INPUT)
    watermarks_before = workspace.state()["high_watermarks"]
    for path in workspace.index_dir.iterdir():
        path.unlink()

    result = workspace.run_index()

    assert result.returncode == 0, result.stderr
    assert "requested=2 upserted=2 skipped=0" in result.stdout
    assert "2 state entries did not match the index" in result.stderr
    assert workspace.index_file_names() == LIVE_FILES
    assert workspace.search("alpha").returncode == 0
    assert workspace.state()["high_watermarks"] == watermarks_before
    assert set(workspace.state()["documents"]) == {ALPHA["chunk_id"], BRAVO["chunk_id"]}


def test_readers_leave_the_index_directory_untouched(workspace: Workspace) -> None:
    workspace.must_index(OLD_INPUT)
    before = workspace.snapshot()

    assert workspace.search("alpha", "hybrid").returncode == 0
    assert workspace.vector_index_status()["status"] == "ok"
    assert build_index_status(index_path=workspace.index_dir).document_count == 2

    assert workspace.snapshot() == before
    assert workspace.index_file_names() == LIVE_FILES
    lock_files = [path.name for path in workspace.index_dir.parent.glob(".*.lock")]
    assert lock_files == [".vector_index.writer.lock"]


def test_manifest_records_hashes_that_match_the_files(workspace: Workspace) -> None:
    workspace.must_index(OLD_INPUT)
    manifest = workspace.manifest()

    assert manifest["files"] == {
        "documents": "documents.jsonl",
        "term_statistics": "term_statistics.json",
        "vectors": "vectors.npy",
    }
    for key, filename in manifest["files"].items():
        path = workspace.index_dir / filename
        assert manifest["files_sha256"][key] == sha256_file(path)
        assert manifest["files_bytes"][key] == path.stat().st_size


def test_index_without_hashes_is_still_readable_and_gains_them_on_the_next_write(
    workspace: Workspace,
) -> None:
    workspace.must_index(OLD_INPUT)
    manifest = workspace.manifest()
    del manifest["files_sha256"]
    del manifest["files_bytes"]
    (workspace.index_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    snapshot = load_index_snapshot(workspace.index_dir)
    assert snapshot is not None
    assert not snapshot.verified
    assert workspace.search("alpha").returncode == 0

    workspace.must_index(NEW_INPUT)

    assert "files_sha256" in workspace.manifest()
    refreshed = load_index_snapshot(workspace.index_dir)
    assert refreshed is not None and refreshed.verified


def test_reconcile_drops_only_state_entries_the_index_does_not_back(
    workspace: Workspace,
) -> None:
    workspace.must_index(NEW_INPUT)
    state = FileWatermarkStore(state_dir=workspace.state_dir).load(
        default_collection_name="unused",
        default_index_version="unused",
    )

    reconciled, stale = reconcile_state_with_index(
        state,
        {
            ALPHA["chunk_id"]: ALPHA["chunk_hash"],
            BRAVO["chunk_id"]: "another-chunk-hash",
        },
    )
    unchanged, nothing_stale = reconcile_state_with_index(
        state,
        {chunk["chunk_id"]: chunk["chunk_hash"] for chunk in NEW_INPUT},
    )

    assert stale == (BRAVO["chunk_id"], CHARLIE["chunk_id"])
    assert set(reconciled.documents) == {ALPHA["chunk_id"]}
    assert reconciled.high_watermarks == state.high_watermarks
    assert nothing_stale == ()
    assert unchanged is state


def build_embedding_record(input_id: str, vector: list[float], text: str) -> dict[str, Any]:
    return {
        "input_id": input_id,
        "vector": vector,
        "text": text,
        "dimension": len(vector),
        "model_name": "deterministic-hash-embedding",
        "model_version": "local-v001",
        "provider_name": "deterministic",
        "metadata": {
            "source_project": "project1",
            "source_system": "local_file",
            "source_entity": "events_sample",
            "source_record_id": input_id,
            "event_timestamp": "2026-06-17T08:30:00+00:00",
            "ingestion_timestamp": "2026-06-17T12:30:00+00:00",
            "schema_version": "source_schema_v001",
            "source_document_hash": f"source-hash-{input_id}",
            "chunk_hash": f"chunk-hash-{input_id}",
            "embedding_model": "deterministic-hash-embedding",
            "embedding_model_version": "local-v001",
            "domain_tag": "streaming_events",
            "pipeline_run_id": "local_project1_adapter",
        },
    }


def test_build_script_writes_a_verified_snapshot(tmp_path: Path) -> None:
    embeddings_path = tmp_path / "embeddings.jsonl"
    index_dir = tmp_path / "vector_index"
    records = [
        build_embedding_record("doc_a", [1.0, 0.0, 0.0], "alpha"),
        build_embedding_record("doc_b", [0.0, 1.0, 0.0], "bravo"),
    ]
    embeddings_path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )

    result = subprocess.run(
        [
            sys.executable,
            "scripts/build_vector_index.py",
            "--input",
            str(embeddings_path),
            "--index-dir",
            str(index_dir),
        ],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert sorted(path.name for path in index_dir.iterdir()) == LIVE_FILES
    snapshot = load_index_snapshot(index_dir)
    assert snapshot is not None and snapshot.verified
    assert snapshot.vectors is not None
    assert np.array_equal(snapshot.vectors, np.asarray([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))


def test_atomic_write_keeps_the_old_file_until_the_rename(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "value.txt"
    atomic_files.atomic_write_bytes(target, b"old")

    def crash_before_the_rename(step: str) -> None:
        if step == "value.txt:written":
            raise SimulatedCrash(step)

    monkeypatch.setattr(atomic_files, "_checkpoint_hook", crash_before_the_rename)
    with pytest.raises(SimulatedCrash):
        atomic_files.atomic_write_bytes(target, b"new")
    monkeypatch.setattr(atomic_files, "_checkpoint_hook", None)

    assert target.read_bytes() == b"old"

    atomic_files.atomic_write_bytes(target, b"new")

    assert target.read_bytes() == b"new"


# Term statistics stored with the index.

DELTA = build_chunk("evt_004", "delta")
ECHO = build_chunk("evt_005", "echoes")
STATISTICS_FILE = "term_statistics.json"


def fresh_count(snapshot: LoadedIndexSnapshot) -> CorpusTermStatistics:
    return CorpusTermStatistics.from_texts(
        document["text"] for document in snapshot.documents if isinstance(document["text"], str)
    )


def load_search_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "search_vector_index_for_statistics_tests",
        REPO_ROOT / "scripts" / "search_vector_index.py",
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rewrite_statistics(workspace: Workspace, data: bytes, *, record_hash: bool) -> None:
    """Replace the statistics file, and with record_hash make the manifest match it."""
    (workspace.index_dir / STATISTICS_FILE).write_bytes(data)
    if record_hash:
        manifest = workspace.manifest()
        manifest["files_sha256"]["term_statistics"] = sha256_bytes(data)
        manifest["files_bytes"]["term_statistics"] = len(data)
        (workspace.index_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def remove_statistics(workspace: Workspace) -> None:
    """Make the index one that was written before the statistics were stored."""
    (workspace.index_dir / STATISTICS_FILE).unlink()
    manifest = workspace.manifest()
    for field in ("files", "files_sha256", "files_bytes"):
        del manifest[field]["term_statistics"]
    (workspace.index_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def test_stored_statistics_equal_a_fresh_count_after_upserts_and_deletes(
    workspace: Workspace,
) -> None:
    delete = ("--delete-missing", "--max-delete-fraction", "1.0")
    steps: list[tuple[list[dict[str, Any]], tuple[str, ...], int]] = [
        (OLD_INPUT, (), 2),
        (NEW_INPUT, (), 3),
        ([ALPHA, CHARLIE], delete, 2),
        ([ALPHA, CHARLIE, DELTA, ECHO], (), 4),
        ([build_chunk("evt_001", "alphabet", version="v2"), ECHO], delete, 2),
        ([ECHO], delete, 1),
    ]

    for chunks, options, document_count in steps:
        workspace.must_index(chunks, *options)
        snapshot = load_index_snapshot(workspace.index_dir)
        assert snapshot is not None and snapshot.verified
        stored = snapshot.term_statistics
        counted = fresh_count(snapshot)

        assert stored is not None
        assert stored.term_rule == TERM_RULE_VERSION
        assert stored.document_count == counted.document_count == document_count
        assert stored.document_frequency == dict(counted.document_frequency)
        assert (workspace.index_dir / STATISTICS_FILE).read_bytes() == term_statistics_bytes(
            term_rule=TERM_RULE_VERSION,
            document_count=counted.document_count,
            document_frequency=counted.document_frequency,
        )

    assert stored.document_frequency == {term: 1 for term in text_terms(ECHO["text"])}
    assert "alpha" not in stored.document_frequency


def test_the_same_documents_give_the_same_statistics_bytes(
    workspace: Workspace, tmp_path_factory: pytest.TempPathFactory
) -> None:
    other = Workspace(root=tmp_path_factory.mktemp("other"))
    workspace.must_index(NEW_INPUT)
    other.must_index(OLD_INPUT)
    other.must_index(NEW_INPUT)

    first = (workspace.index_dir / STATISTICS_FILE).read_bytes()

    assert first == (other.index_dir / STATISTICS_FILE).read_bytes()
    assert first.endswith(b"\n") and b" " not in first
    assert list(json.loads(first)["document_frequency"]) == sorted(
        json.loads(first)["document_frequency"]
    )
    assert term_statistics_bytes(
        term_rule="r", document_count=2, document_frequency={"b": 1, "a": 2}
    ) == term_statistics_bytes(
        term_rule="r", document_count=2, document_frequency={"a": 2, "b": 1}
    )


def test_the_build_writes_the_statistics_without_changing_documents_or_vectors(
    workspace: Workspace, uninterrupted: dict[str, Any]
) -> None:
    workspace.must_index(OLD_INPUT)
    workspace.must_index(NEW_INPUT)
    manifest = workspace.manifest()

    assert (workspace.index_dir / "documents.jsonl").read_bytes() == uninterrupted["documents"]
    assert (workspace.index_dir / "vectors.npy").read_bytes() == uninterrupted["vectors"]
    assert manifest["files_sha256"] == uninterrupted["files_sha256"]
    assert sorted(manifest["files_sha256"]) == ["documents", "term_statistics", "vectors"]


@pytest.mark.parametrize("mode", ("keyword", "vector", "hybrid"))
def test_statistics_that_do_not_match_the_manifest_make_the_index_inconsistent(
    mode: str, workspace: Workspace, tmp_path_factory: pytest.TempPathFactory
) -> None:
    workspace.must_index(OLD_INPUT)
    torn_vectors = Workspace(root=tmp_path_factory.mktemp("torn"))
    torn_vectors.must_index(OLD_INPUT)
    torn_vectors.tear()
    expected = torn_vectors.search("alpha", mode)

    data = (workspace.index_dir / STATISTICS_FILE).read_bytes()
    rewrite_statistics(workspace, data.replace(b'"alpha":1', b'"alpha":2'), record_hash=False)
    result = workspace.search("alpha", mode)

    assert result.returncode == expected.returncode == 4
    assert result.stdout == ""
    assert "is inconsistent" in result.stderr
    assert "Refusing to read it" in result.stderr
    assert result.stderr.replace(str(workspace.index_dir), "") == expected.stderr.replace(
        str(torn_vectors.index_dir), ""
    )


def test_statistics_that_do_not_match_are_reported_like_a_torn_vectors_file(
    workspace: Workspace,
) -> None:
    workspace.must_index(OLD_INPUT)
    manifest_path = workspace.index_dir / "manifest.json"
    (workspace.index_dir / STATISTICS_FILE).write_bytes(b"{}\n")

    status = build_index_status(index_path=workspace.index_dir)
    check = workspace.vector_index_status()

    assert status.status == "error"
    assert status.document_count == 0
    assert build_index_summary(index_path=workspace.index_dir).status == "error"
    assert check["status"] == "invalid"
    assert "inconsistent vector index" in check["error"]
    with pytest.raises(ValueError, match="is inconsistent"):
        build_index_age_observation_snapshot(manifest_path)


def test_a_missing_statistics_file_that_the_manifest_names_makes_the_index_inconsistent(
    workspace: Workspace,
) -> None:
    workspace.must_index(OLD_INPUT)
    (workspace.index_dir / STATISTICS_FILE).unlink()

    assert workspace.search("alpha").returncode == 4
    assert build_index_status(index_path=workspace.index_dir).status == "error"
    with pytest.raises(IndexSnapshotError, match="is inconsistent"):
        load_index_snapshot(workspace.index_dir, attempts=1)


def test_statistics_that_match_their_hash_but_cannot_be_read_make_the_index_inconsistent(
    workspace: Workspace,
) -> None:
    workspace.must_index(OLD_INPUT)
    rewrite_statistics(workspace, b'{"format_version":1}\n', record_hash=True)

    result = workspace.search("alpha")

    assert result.returncode == 4
    assert "is inconsistent" in result.stderr
    with pytest.raises(IndexSnapshotError, match="term statistics"):
        load_index_snapshot(workspace.index_dir, attempts=1)
    resolved = resolve_index_snapshot(workspace.index_dir)
    assert resolved is not None and resolved.verified
    with pytest.raises(IndexSnapshotError, match="term statistics"):
        check_term_statistics(workspace.index_dir, resolved)
    status = build_index_status(index_path=workspace.index_dir)
    assert (status.status, status.document_count) == ("error", 0)
    assert build_index_summary(index_path=workspace.index_dir).status == "error"


def test_the_statistics_check_passes_a_snapshot_that_is_readable_or_names_none(
    workspace: Workspace,
) -> None:
    workspace.must_index(OLD_INPUT)
    with_statistics = resolve_index_snapshot(workspace.index_dir)
    assert with_statistics is not None
    assert with_statistics.term_statistics_path is not None
    check_term_statistics(workspace.index_dir, with_statistics)

    remove_statistics(workspace)
    without_statistics = resolve_index_snapshot(workspace.index_dir)
    assert without_statistics is not None
    assert without_statistics.term_statistics_path is None
    check_term_statistics(workspace.index_dir, without_statistics)
    assert build_index_status(index_path=workspace.index_dir).status == "ok"


@pytest.mark.parametrize("crash_point", WRITE_POINTS)
def test_no_staged_file_is_left_after_an_interrupted_write_and_the_next_one(
    crash_point: str,
    workspace: Workspace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace.must_index(OLD_INPUT)
    workspace.write_chunks(NEW_INPUT)
    monkeypatch.setattr(sys, "argv", workspace.index_arguments())

    def crash_at_the_chosen_point(step: str) -> None:
        if step == crash_point:
            raise SimulatedCrash(step)

    monkeypatch.setattr(atomic_files, "_checkpoint_hook", crash_at_the_chosen_point)
    with pytest.raises(SimulatedCrash):
        INDEX_SCRIPT.run()
    monkeypatch.setattr(atomic_files, "_checkpoint_hook", None)

    position = WRITE_POINTS.index(crash_point)
    staged = WRITE_POINTS.index("stage:term_statistics.json:done")
    promoted = WRITE_POINTS.index("promote:term_statistics.json:done")
    left_over = workspace.index_file_names()
    assert (STATISTICS_FILE + ".next" in left_over) is (staged <= position < promoted)
    assert (f".{STATISTICS_FILE}.next.tmp" in left_over) is (
        crash_point == "stage:term_statistics.json:written"
    )

    assert INDEX_SCRIPT.run() == 0

    names = workspace.index_file_names()
    assert [name for name in names if name.endswith((".next", ".tmp"))] == []
    assert names == LIVE_FILES


def test_a_staged_statistics_file_left_alone_is_removed_by_the_recovery(
    workspace: Workspace,
) -> None:
    workspace.must_index(OLD_INPUT)
    before = workspace.snapshot()
    (workspace.index_dir / (STATISTICS_FILE + ".next")).write_bytes(b"left over\n")
    (workspace.index_dir / f".{STATISTICS_FILE}.next.tmp").write_bytes(b"left over\n")

    with index_writer_lock(workspace.index_dir):
        outcome = recover_index_snapshot(workspace.index_dir)

    assert outcome == "discarded"
    assert workspace.index_file_names() == LIVE_FILES
    assert workspace.snapshot() == before


@pytest.mark.parametrize("mode", ("keyword", "vector", "hybrid"))
def test_an_index_written_without_statistics_is_read_and_searched_as_before(
    mode: str, workspace: Workspace
) -> None:
    workspace.must_index(NEW_INPUT)
    with_statistics = workspace.search("charlie records", mode)
    remove_statistics(workspace)

    snapshot = load_index_snapshot(workspace.index_dir)
    without_statistics = workspace.search("charlie records", mode)

    assert snapshot is not None and snapshot.verified
    assert snapshot.term_statistics is None
    assert without_statistics.returncode == 0, without_statistics.stderr
    assert without_statistics.stdout == with_statistics.stdout
    assert "query_term_coverage" in without_statistics.stdout
    assert workspace.index_file_names() == ["documents.jsonl", "manifest.json", "vectors.npy"]
    assert build_index_status(index_path=workspace.index_dir).status == "ok"
    assert build_index_status(index_path=workspace.index_dir).document_count == 3
    assert build_index_summary(index_path=workspace.index_dir).vector_count == 3
    assert workspace.vector_index_status()["status"] == "ok"


def test_an_index_written_without_statistics_gains_them_on_the_next_write(
    workspace: Workspace,
) -> None:
    workspace.must_index(OLD_INPUT)
    remove_statistics(workspace)

    workspace.must_index(NEW_INPUT)
    snapshot = load_index_snapshot(workspace.index_dir)

    assert workspace.index_file_names() == LIVE_FILES
    assert snapshot is not None and snapshot.term_statistics is not None
    assert snapshot.term_statistics.document_count == 3


def test_a_stray_statistics_file_that_the_manifest_does_not_name_is_ignored(
    workspace: Workspace,
) -> None:
    workspace.must_index(OLD_INPUT)
    expected = workspace.search("alpha").stdout
    remove_statistics(workspace)
    (workspace.index_dir / STATISTICS_FILE).write_bytes(b"not statistics")

    snapshot = load_index_snapshot(workspace.index_dir)

    assert snapshot is not None and snapshot.term_statistics is None
    assert workspace.search("alpha").stdout == expected


def test_an_index_without_hashes_does_not_use_a_statistics_file(workspace: Workspace) -> None:
    workspace.must_index(OLD_INPUT)
    expected = workspace.search("alpha").stdout
    manifest = workspace.manifest()
    del manifest["files_sha256"]
    del manifest["files_bytes"]
    (workspace.index_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (workspace.index_dir / STATISTICS_FILE).write_bytes(b"not statistics")

    snapshot = load_index_snapshot(workspace.index_dir)

    assert snapshot is not None and not snapshot.verified
    assert snapshot.term_statistics is None
    assert workspace.search("alpha").stdout == expected


def test_statistics_counted_under_another_term_rule_are_not_used(workspace: Workspace) -> None:
    workspace.must_index(NEW_INPUT)
    expected = workspace.search("charlie records").stdout
    wrong = term_statistics_bytes(
        term_rule="another_rule", document_count=3, document_frequency={"charlie": 3}
    )
    rewrite_statistics(workspace, wrong, record_hash=True)

    result = workspace.search("charlie records")

    assert result.returncode == 0, result.stderr
    assert result.stdout == expected


def test_the_search_counts_nothing_when_verified_statistics_are_stored() -> None:
    search_script = load_search_script()
    documents = [{"document_id": "a", "text": "alpha bravo"}, {"document_id": "b", "text": "alpha"}]
    stored = StoredTermStatistics(
        term_rule=TERM_RULE_VERSION, document_count=7, document_frequency={"zulu": 5}
    )

    def snapshot(*, verified: bool, statistics: StoredTermStatistics | None) -> Any:
        return LoadedIndexSnapshot(
            manifest={}, vectors=None, documents=documents, verified=verified,
            term_statistics=statistics,
        )  # fmt: skip

    used = search_script.term_statistics_for_snapshot(snapshot(verified=True, statistics=stored))
    unverified = search_script.term_statistics_for_snapshot(
        snapshot(verified=False, statistics=stored)
    )
    absent = search_script.term_statistics_for_snapshot(snapshot(verified=True, statistics=None))

    assert (used.document_count, dict(used.document_frequency)) == (7, {"zulu": 5})
    for counted in (unverified, absent):
        assert counted.document_count == 2
        assert dict(counted.document_frequency) == {"alpha": 2, "bravo": 1}


def statistics_payload(**changes: Any) -> dict[str, Any]:
    payload = {
        "format_version": 1,
        "term_rule": "r",
        "document_count": 1,
        "document_frequency": {"a": 1},
    }
    return payload | changes


@pytest.mark.parametrize(
    "payload",
    [
        [],
        {},
        statistics_payload(format_version=2),
        statistics_payload(term_rule=""),
        statistics_payload(document_count=-1),
        statistics_payload(document_count=True),
        statistics_payload(document_count=1.0),
        statistics_payload(document_frequency=[]),
        statistics_payload(document_frequency={"a": 0}),
        statistics_payload(document_frequency={"a": 2}),
        statistics_payload(document_frequency={"a": "1"}),
        statistics_payload(document_frequency={"a": True}),
    ],
)
def test_malformed_statistics_are_refused(payload: Any) -> None:
    assert parse_term_statistics(json.dumps(statistics_payload()).encode("utf-8"))
    with pytest.raises(ValueError):
        parse_term_statistics(json.dumps(payload).encode("utf-8"))


def test_statistics_round_trip_exactly() -> None:
    frequency = {"alpha": 3, "isolation_forest:v004": 1, "caf" + chr(0xE9): 2, "v003": 3}
    data = term_statistics_bytes(term_rule="r", document_count=3, document_frequency=frequency)

    parsed = parse_term_statistics(data)

    assert parsed == StoredTermStatistics(
        term_rule="r", document_count=3, document_frequency=frequency
    )
    assert data.isascii()


def test_statistics_that_cannot_be_parsed_are_reported_by_the_status_check(
    workspace: Workspace,
) -> None:
    workspace.must_index(OLD_INPUT)
    assert workspace.vector_index_status()["status"] == "ok"

    rewrite_statistics(workspace, b'{"format_version":1}\n', record_hash=True)
    status = workspace.vector_index_status()

    assert workspace.search("alpha").returncode == 4
    assert status["status"] == "invalid"
    assert "inconsistent vector index" in status["error"]
    assert "term statistics" in status["error"]


def test_statistics_that_cannot_be_parsed_are_refused_by_the_alert_reader(
    workspace: Workspace,
) -> None:
    workspace.must_index(OLD_INPUT)
    manifest_path = workspace.index_dir / "manifest.json"
    assert build_index_age_observation_snapshot(manifest_path).details["vector_count"] == 2

    rewrite_statistics(workspace, b'{"format_version":1}\n', record_hash=True)

    assert workspace.search("alpha").returncode == 4
    with pytest.raises(ValueError, match="term statistics"):
        build_index_age_observation_snapshot(manifest_path)

"""Tests for index deletes and the embedding-dimension check.

A run may delete an index entry only when the entry belongs to a source that
the input contains and its document ID is absent from the input. A run with a
different embedding dimension is refused before anything is written.
"""

from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from project5_ai.indexing.indexer import (
    apply_incremental_plan,
    build_source_key,
    plan_incremental_index,
    plan_index_deletions,
)
from project5_ai.indexing.watermarks import IndexedDocumentState, WatermarkState

REPO_ROOT = Path(__file__).resolve().parents[1]
EVENTS_KEY = "project1.local_file.events_sample"
ORDERS_KEY = "project2.local_file.orders"
EARLY = "2026-06-17T12:30:00+00:00"
LATE = "2026-06-17T12:45:00+00:00"


def chunk_id(source_entity: str, record_id: str) -> str:
    return f"chunk_ragdoc_{source_entity}_{record_id}_0000"


def build_chunk(
    record_id: str,
    word: str,
    *,
    source_project: str = "project1",
    source_entity: str = "events_sample",
    ingestion_timestamp: str = EARLY,
) -> dict[str, Any]:
    text = f"Record about {word} from the {source_entity} source"
    return {
        "chunk_id": chunk_id(source_entity, record_id),
        "chunk_hash": f"chunk-hash-{record_id}",
        "text": text,
        "word_count": len(text.split()),
        "metadata": {
            "source_project": source_project,
            "source_system": "local_file",
            "source_entity": source_entity,
            "source_record_id": record_id,
            "source_document_hash": f"source-hash-{record_id}",
            "event_timestamp": "2026-06-17T08:30:00+00:00",
            "ingestion_timestamp": ingestion_timestamp,
            "schema_version": "source_schema_v001",
            "domain_tag": "streaming_events",
        },
    }


ALPHA = build_chunk("evt_001", "alpha")
BRAVO = build_chunk("evt_002", "bravo", ingestion_timestamp=LATE)
CHARLIE = build_chunk("evt_003", "charlie")
OSCAR = build_chunk("order_001", "oscar", source_project="project2", source_entity="orders")


def build_embedding_record(
    record_id: str,
    *,
    ingestion_timestamp: str = EARLY,
) -> dict[str, Any]:
    return {
        "input_id": chunk_id("events_sample", record_id),
        "text_hash": f"text-hash-{record_id}",
        "text": f"Record {record_id}",
        "metadata": {
            "chunk_hash": f"chunk-hash-{record_id}",
            "source_document_hash": f"source-hash-{record_id}",
            "source_project": "project1",
            "source_system": "local_file",
            "source_entity": "events_sample",
            "source_record_id": record_id,
            "embedding_model": "deterministic-hash-embedding",
            "embedding_model_version": "local-v001",
            "event_timestamp": "2026-06-17T08:30:00+00:00",
            "ingestion_timestamp": ingestion_timestamp,
        },
    }


def build_tracked_document(record_id: str, *, ingestion_timestamp: str) -> IndexedDocumentState:
    return IndexedDocumentState(
        document_id=chunk_id("events_sample", record_id),
        content_hash=f"text-hash-{record_id}",
        chunk_hash=f"chunk-hash-{record_id}",
        source_document_hash=f"source-hash-{record_id}",
        source_project="project1",
        source_system="local_file",
        source_entity="events_sample",
        source_record_id=record_id,
        embedding_model="deterministic-hash-embedding",
        embedding_model_version="local-v001",
        index_version="index_v001",
        event_timestamp=datetime(2026, 6, 17, 8, 30, tzinfo=UTC),
        ingestion_timestamp=datetime.fromisoformat(ingestion_timestamp),
        indexed_at=datetime(2026, 6, 18, 9, 15, tzinfo=UTC),
    )


def build_state_with_two_documents() -> WatermarkState:
    return WatermarkState(
        collection_name="project5_local",
        index_version="index_v001",
        high_watermarks={EVENTS_KEY: LATE},
        documents={
            chunk_id("events_sample", "evt_001"): build_tracked_document(
                "evt_001", ingestion_timestamp=EARLY
            ),
            chunk_id("events_sample", "evt_002"): build_tracked_document(
                "evt_002", ingestion_timestamp=LATE
            ),
        },
    )


@pytest.mark.parametrize(
    ("parts", "expected"),
    (
        (("project1", "local_file", "events_sample"), EVENTS_KEY),
        (("project1", "local_file", None), None),
        (("project1", "  ", "events_sample"), None),
        (("project1", 7, "events_sample"), None),
    ),
)
def test_build_source_key_needs_all_three_parts(
    parts: tuple[Any, Any, Any],
    expected: str | None,
) -> None:
    assert build_source_key(*parts) == expected


def test_deletion_plan_selects_only_missing_entries_of_covered_sources() -> None:
    state = build_state_with_two_documents()
    plan = plan_incremental_index(
        [build_embedding_record("evt_001")],
        state,
        index_version="index_v001",
    )

    deletion_plan = plan_index_deletions(
        plan,
        {
            chunk_id("events_sample", "evt_001"): EVENTS_KEY,
            chunk_id("events_sample", "evt_002"): EVENTS_KEY,
            chunk_id("orders", "order_001"): ORDERS_KEY,
            "entry_without_source": None,
        },
    )

    assert deletion_plan.covered_source_keys == (EVENTS_KEY,)
    assert deletion_plan.in_scope_document_ids == (
        chunk_id("events_sample", "evt_001"),
        chunk_id("events_sample", "evt_002"),
    )
    assert deletion_plan.document_ids_to_delete == (chunk_id("events_sample", "evt_002"),)
    assert deletion_plan.delete_count == 1
    assert deletion_plan.delete_fraction == 0.5


def test_deletion_plan_selects_nothing_outside_the_covered_sources() -> None:
    plan = plan_incremental_index(
        [build_embedding_record("evt_001")],
        build_state_with_two_documents(),
        index_version="index_v001",
    )

    deletion_plan = plan_index_deletions(
        plan,
        {chunk_id("orders", "order_001"): ORDERS_KEY, "entry_without_source": None},
    )

    assert deletion_plan.in_scope_document_ids == ()
    assert deletion_plan.document_ids_to_delete == ()
    assert deletion_plan.delete_fraction == 0.0


def test_apply_removes_deleted_documents_and_keeps_the_high_watermark() -> None:
    state = build_state_with_two_documents()
    plan = plan_incremental_index(
        [build_embedding_record("evt_001")],
        state,
        index_version="index_v001",
    )

    result = apply_incremental_plan(
        state,
        plan,
        index_version="index_v001",
        deleted_document_ids=(chunk_id("events_sample", "evt_002"),),
    )

    assert result.skipped_count == 1
    assert result.deleted_count == 1
    assert set(result.state.documents) == {chunk_id("events_sample", "evt_001")}
    assert result.state.high_watermarks == {EVENTS_KEY: LATE}


def test_apply_refuses_to_delete_a_document_that_is_in_the_input() -> None:
    state = build_state_with_two_documents()
    plan = plan_incremental_index(
        [build_embedding_record("evt_001")],
        state,
        index_version="index_v001",
    )

    with pytest.raises(ValueError, match="present in the input"):
        apply_incremental_plan(
            state,
            plan,
            index_version="index_v001",
            deleted_document_ids=(chunk_id("events_sample", "evt_001"),),
        )


def test_watermark_state_records_the_dimension_and_reads_state_without_one() -> None:
    state = build_state_with_two_documents().with_embedding_dimension(64)
    payload = state.to_dict()

    assert payload["embedding_dimension"] == 64
    assert WatermarkState.from_dict(payload).embedding_dimension == 64

    del payload["embedding_dimension"]
    assert WatermarkState.from_dict(payload).embedding_dimension is None

    for invalid in (0, -1, True, "64"):
        with pytest.raises(ValueError, match="embedding_dimension"):
            WatermarkState(
                collection_name="project5_local",
                index_version="index_v001",
                embedding_dimension=invalid,
            )


@dataclass(frozen=True)
class IndexWorkspace:
    """One temporary index, state directory, and chunks file."""

    root: Path

    @property
    def chunks_path(self) -> Path:
        return self.root / "chunks.jsonl"

    @property
    def index_dir(self) -> Path:
        return self.root / "vector_index"

    @property
    def state_dir(self) -> Path:
        return self.root / "state"

    def run_index(self, *options: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                sys.executable,
                "scripts/incremental_index.py",
                "--chunks",
                str(self.chunks_path),
                "--index-dir",
                str(self.index_dir),
                "--state-dir",
                str(self.state_dir),
                *options,
            ],
            cwd=REPO_ROOT,
            check=False,
            capture_output=True,
            text=True,
        )

    def index(
        self,
        chunks: list[dict[str, Any]],
        *options: str,
    ) -> subprocess.CompletedProcess[str]:
        self.chunks_path.write_text(
            "".join(json.dumps(chunk, sort_keys=True) + "\n" for chunk in chunks),
            encoding="utf-8",
        )
        return self.run_index(*options)

    def must_index(self, chunks: list[dict[str, Any]], *options: str) -> str:
        result = self.index(chunks, *options)
        assert result.returncode == 0, result.stderr
        return result.stdout.strip()

    def document_ids(self) -> list[str]:
        lines = (self.index_dir / "documents.jsonl").read_text(encoding="utf-8").splitlines()
        return [json.loads(line)["document_id"] for line in lines if line.strip()]

    def state(self) -> dict[str, Any]:
        return json.loads((self.state_dir / "watermarks.json").read_text(encoding="utf-8"))

    def manifest(self) -> dict[str, Any]:
        return json.loads((self.index_dir / "manifest.json").read_text(encoding="utf-8"))

    def search(self, word: str) -> str:
        result = subprocess.run(
            [
                sys.executable,
                "scripts/search_vector_index.py",
                "--index-dir",
                str(self.index_dir),
                "--query",
                word,
                "--mode",
                "keyword",
            ],
            cwd=REPO_ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr
        return result.stdout

    def snapshot(self) -> dict[str, bytes]:
        files = sorted(self.index_dir.glob("*")) + sorted(self.state_dir.glob("*"))
        return {str(path.relative_to(self.root)): path.read_bytes() for path in files}


@pytest.fixture
def workspace(tmp_path: Path) -> IndexWorkspace:
    return IndexWorkspace(root=tmp_path)


def test_removed_record_disappears_from_index_state_and_search(
    workspace: IndexWorkspace,
) -> None:
    workspace.must_index([ALPHA, BRAVO])
    assert BRAVO["chunk_id"] in workspace.search("bravo")

    output = workspace.must_index([ALPHA], "--delete-missing")

    assert "requested=1 upserted=0 skipped=1" in output
    assert "vector_count=1" in output
    assert output.endswith(" deleted=1 dimension=64")
    assert workspace.document_ids() == [ALPHA["chunk_id"]]
    assert set(workspace.state()["documents"]) == {ALPHA["chunk_id"]}
    assert workspace.manifest()["deleted_count"] == 1
    assert workspace.manifest()["vector_count"] == 1
    search_output = workspace.search("bravo")
    assert BRAVO["chunk_id"] not in search_output
    assert "results=0" in search_output
    assert ALPHA["chunk_id"] in workspace.search("alpha")


def test_nothing_is_deleted_without_the_option(workspace: IndexWorkspace) -> None:
    workspace.must_index([ALPHA, BRAVO])

    output = workspace.must_index([ALPHA])

    assert output.endswith(" deleted=0 dimension=64")
    assert workspace.document_ids() == [ALPHA["chunk_id"], BRAVO["chunk_id"]]
    assert set(workspace.state()["documents"]) == {ALPHA["chunk_id"], BRAVO["chunk_id"]}
    assert workspace.manifest()["deleted_count"] == 0
    assert BRAVO["chunk_id"] in workspace.search("bravo")


def test_record_from_a_source_the_run_did_not_cover_survives(
    workspace: IndexWorkspace,
) -> None:
    workspace.must_index([ALPHA, BRAVO, OSCAR])

    output = workspace.must_index([ALPHA], "--delete-missing")

    assert output.endswith(" deleted=1 dimension=64")
    assert workspace.document_ids() == [ALPHA["chunk_id"], OSCAR["chunk_id"]]
    assert set(workspace.state()["documents"]) == {ALPHA["chunk_id"], OSCAR["chunk_id"]}
    assert OSCAR["chunk_id"] in workspace.search("oscar")


def test_empty_chunks_file_deletes_nothing_and_fails_clearly(
    workspace: IndexWorkspace,
) -> None:
    workspace.must_index([ALPHA, BRAVO])
    before = workspace.snapshot()

    result = workspace.index([], "--delete-missing")

    assert result.returncode == 1
    assert "no chunks found in input file" in result.stderr
    assert "were not changed" in result.stderr
    assert workspace.snapshot() == before


def test_truncated_chunks_file_fails_before_any_write(workspace: IndexWorkspace) -> None:
    workspace.must_index([ALPHA, BRAVO])
    before = workspace.snapshot()
    complete_line = json.dumps(ALPHA, sort_keys=True)
    workspace.chunks_path.write_text(
        complete_line + "\n" + json.dumps(BRAVO, sort_keys=True)[:40],
        encoding="utf-8",
    )

    result = workspace.run_index("--delete-missing")

    assert result.returncode == 1
    assert "invalid JSON" in result.stderr
    assert workspace.snapshot() == before


def test_mass_delete_is_refused_until_the_limit_is_raised(workspace: IndexWorkspace) -> None:
    workspace.must_index([ALPHA, BRAVO, CHARLIE])
    before = workspace.snapshot()

    refused = workspace.index([ALPHA], "--delete-missing")

    assert refused.returncode == 1
    assert "refusing to delete 2 of 3 indexed entries" in refused.stderr
    assert "Nothing was changed" in refused.stderr
    assert workspace.snapshot() == before

    output = workspace.must_index([ALPHA], "--delete-missing", "--max-delete-fraction", "1.0")

    assert output.endswith(" deleted=2 dimension=64")
    assert workspace.document_ids() == [ALPHA["chunk_id"]]


def test_dimension_change_is_refused_and_leaves_a_usable_index(
    workspace: IndexWorkspace,
) -> None:
    workspace.must_index([ALPHA, BRAVO])
    before = workspace.snapshot()

    refused = workspace.index([ALPHA, BRAVO, CHARLIE], "--dimension", "32")

    assert refused.returncode == 1
    assert "existing index uses dimension 64" in refused.stderr
    assert "requested --dimension 32" in refused.stderr
    assert "Nothing was changed" in refused.stderr
    assert str(workspace.index_dir) in refused.stderr
    assert workspace.snapshot() == before
    assert ALPHA["chunk_id"] in workspace.search("alpha")

    output = workspace.must_index([ALPHA, BRAVO, CHARLIE])

    assert "requested=3 upserted=1 skipped=2" in output
    assert "vector_count=3" in output
    assert workspace.manifest()["dimension"] == 64
    assert workspace.state()["embedding_dimension"] == 64
    assert CHARLIE["chunk_id"] in workspace.search("charlie")


def test_index_and_state_written_before_the_dimension_was_recorded(
    workspace: IndexWorkspace,
) -> None:
    workspace.must_index([ALPHA, BRAVO])
    state_path = workspace.state_dir / "watermarks.json"
    old_state = workspace.state()
    del old_state["embedding_dimension"]
    state_path.write_text(json.dumps(old_state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    manifest_path = workspace.index_dir / "manifest.json"
    old_manifest = workspace.manifest()
    del old_manifest["deleted_count"]
    manifest_path.write_text(json.dumps(old_manifest, indent=2, sort_keys=True) + "\n")

    refused = workspace.index([ALPHA, BRAVO], "--dimension", "32")

    assert refused.returncode == 1
    assert "existing index uses dimension 64" in refused.stderr
    assert "embedding_dimension" not in workspace.state()

    output = workspace.must_index([ALPHA, BRAVO])

    assert "requested=2 upserted=0 skipped=2" in output
    assert workspace.state()["embedding_dimension"] == 64
    assert workspace.manifest()["deleted_count"] == 0


def test_state_dimension_is_checked_when_the_index_files_are_missing(
    workspace: IndexWorkspace,
) -> None:
    workspace.must_index([ALPHA, BRAVO])
    for path in workspace.index_dir.glob("*"):
        path.unlink()

    refused = workspace.index([ALPHA, BRAVO], "--dimension", "32")

    assert refused.returncode == 1
    assert "existing watermark state uses dimension 64" in refused.stderr
    assert list(workspace.index_dir.glob("*")) == []


def test_delete_does_not_move_the_high_watermark_backwards(workspace: IndexWorkspace) -> None:
    workspace.must_index([ALPHA, BRAVO])
    assert workspace.state()["high_watermarks"] == {EVENTS_KEY: LATE}

    workspace.must_index([ALPHA], "--delete-missing")

    assert workspace.state()["high_watermarks"] == {EVENTS_KEY: LATE}


def test_output_line_keeps_existing_fields_in_order_and_appends_new_ones(
    workspace: IndexWorkspace,
) -> None:
    output = workspace.must_index([ALPHA, BRAVO])

    assert re.fullmatch(
        r"incremental_index requested=2 upserted=2 skipped=0 late_or_reprocessed=0 "
        r"vector_count=2 collection=project5_local index_version=local-index-v001 "
        r"index_dir=\S+ state=\S+ deleted=0 dimension=64",
        output,
    )


def load_pipeline_runner() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "run_local_pipeline_for_delete_tests",
        REPO_ROOT / "scripts" / "run_local_pipeline.py",
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_pipeline_runner_passes_delete_missing_only_when_asked(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = load_pipeline_runner()
    base_arguments = ["run_local_pipeline.py", "--repo-root", str(tmp_path), "--mode", "sample"]

    monkeypatch.setattr(sys, "argv", base_arguments)
    default_commands = runner.build_stage_commands(runner.parse_args())

    monkeypatch.setattr(sys, "argv", [*base_arguments, "--delete-missing"])
    delete_commands = runner.build_stage_commands(runner.parse_args())

    assert all("--delete-missing" not in command for command in default_commands.values())
    assert delete_commands["index"][-3:] == [
        "--delete-missing",
        "--source-summary",
        str(tmp_path / "data" / "generated" / "source_extract_summary.json"),
    ]
    assert default_commands["index"][-2] == "--source-summary"
    assert [
        name for name, command in delete_commands.items() if "--delete-missing" in command
    ] == ["index"]

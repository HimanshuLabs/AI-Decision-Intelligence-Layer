"""Tests for the pipeline stage list and for index metadata consistency.

Every pipeline stage must feed the next one, the index stage must embed only
what changed, and the backend label, update time, and embedding model version
must agree between the manifest, the API, and the search script.
"""

from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from project5_ai.api.app import build_index_status
from project5_ai.embeddings import deterministic_text_embedding
from project5_ai.embeddings.deterministic import DeterministicEmbeddingProvider
from project5_ai.indexing.index_snapshot import load_index_snapshot, write_index_snapshot
from project5_ai.vector_store import LocalNumpyVectorStore

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_STAGES = [
    "preflight",
    "extract",
    "generate",
    "validate",
    "chunk",
    "index",
    "evaluate",
    "alerts",
    "status",
]


def load_script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        f"{name}_for_stage_metadata_tests",
        REPO_ROOT / "scripts" / f"{name}.py",
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


INDEX_SCRIPT = load_script("incremental_index")
RUNNER_SCRIPT = load_script("run_local_pipeline")


def build_chunk(record_id: str, word: str, *, version: str = "v1") -> dict[str, Any]:
    text = f"Record about {word} from the events source"
    return {
        "chunk_id": f"chunk_ragdoc_events_sample_{record_id}_0000",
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

    def write_chunks(self, chunks: list[dict[str, Any]]) -> None:
        self.chunks_path.write_text(
            "".join(json.dumps(chunk, sort_keys=True) + "\n" for chunk in chunks),
            encoding="utf-8",
        )

    def must_index(self, chunks: list[dict[str, Any]], *options: str) -> str:
        self.write_chunks(chunks)
        result = subprocess.run(
            [sys.executable, *self.index_arguments(*options)],
            cwd=REPO_ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr
        return result.stdout.strip()

    def search(self, word: str, mode: str) -> subprocess.CompletedProcess[str]:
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

    def rewrite_manifest(self, manifest: dict[str, Any]) -> None:
        (self.index_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )


@pytest.fixture
def workspace(tmp_path: Path) -> Workspace:
    return Workspace(root=tmp_path)


def test_pipeline_runs_nine_stages_and_has_no_embed_stage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    arguments = ["run_local_pipeline.py", "--repo-root", str(tmp_path), "--mode", "sample"]

    monkeypatch.setattr(sys, "argv", [*arguments, "--dry-run"])
    report = RUNNER_SCRIPT.run_pipeline(RUNNER_SCRIPT.parse_args())

    assert [stage["name"] for stage in report["stages"]] == EXPECTED_STAGES
    assert all("embed_chunks.py" not in " ".join(stage["command"]) for stage in report["stages"])
    assert "embeddings" not in RUNNER_SCRIPT.artifact_paths(tmp_path)

    monkeypatch.setattr(sys, "argv", [*arguments, "--stage", "embed"])
    with pytest.raises(SystemExit):
        RUNNER_SCRIPT.parse_args()


def test_index_stage_embeds_only_new_or_changed_chunks(
    workspace: Workspace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    embedded_ids: list[str] = []
    original_embed = DeterministicEmbeddingProvider.embed

    def counting_embed(self: DeterministicEmbeddingProvider, request: Any) -> Any:
        embedded_ids.append(request.input_id)
        return original_embed(self, request)

    monkeypatch.setattr(DeterministicEmbeddingProvider, "embed", counting_embed)
    monkeypatch.setattr(sys, "argv", workspace.index_arguments())

    workspace.write_chunks([ALPHA, BRAVO])
    assert INDEX_SCRIPT.run() == 0
    assert embedded_ids == [ALPHA["chunk_id"], BRAVO["chunk_id"]]

    embedded_ids.clear()
    assert INDEX_SCRIPT.run() == 0
    assert embedded_ids == []

    workspace.write_chunks([ALPHA, BRAVO_CHANGED, CHARLIE])
    assert INDEX_SCRIPT.run() == 0
    assert embedded_ids == [BRAVO_CHANGED["chunk_id"], CHARLIE["chunk_id"]]


def test_every_indexed_vector_is_the_embedding_of_its_own_text(workspace: Workspace) -> None:
    workspace.must_index([ALPHA, BRAVO])
    workspace.must_index([ALPHA, BRAVO_CHANGED, CHARLIE])

    snapshot = load_index_snapshot(workspace.index_dir)
    assert snapshot is not None and snapshot.vectors is not None
    manifest = snapshot.manifest

    assert [document["text"] for document in snapshot.documents] == [
        ALPHA["text"],
        BRAVO_CHANGED["text"],
        CHARLIE["text"],
    ]
    for row, document in zip(snapshot.vectors, snapshot.documents, strict=True):
        expected = deterministic_text_embedding(
            document["text"],
            dimension=manifest["dimension"],
            model_version=manifest["embedding_model_version"],
        )
        assert np.allclose(row, expected)
        assert document["metadata"]["chunk_hash"].startswith("chunk-hash-")


def test_manifest_records_the_embedding_provider_model_and_version(
    workspace: Workspace,
) -> None:
    workspace.must_index([ALPHA, BRAVO])
    provider = DeterministicEmbeddingProvider()
    manifest = workspace.manifest()

    assert manifest["manifest_version"] == 2
    assert manifest["embedding_provider"] == provider.provider_name
    assert manifest["embedding_model"] == provider.model_name
    assert manifest["embedding_model_version"] == provider.model_version


def test_write_index_snapshot_refuses_a_manifest_without_the_embedding_model(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="embedding_model_version"):
        write_index_snapshot(
            tmp_path / "vector_index",
            vectors=np.zeros((1, 3)),
            document_lines=["{}\n"],
            manifest={"embedding_model": "some-model"},
        )

    assert not (tmp_path / "vector_index").exists()


def test_api_status_uses_the_manifest_backend_label_and_update_time(
    workspace: Workspace,
) -> None:
    workspace.must_index([ALPHA, BRAVO])
    manifest = workspace.manifest()

    status = build_index_status(index_path=workspace.index_dir)

    assert status.backend == "local_numpy"
    assert status.backend == manifest["backend_name"]
    assert status.backend == LocalNumpyVectorStore(collection_name="any").backend_name
    assert status.last_updated_at == datetime.fromisoformat(manifest["updated_at"])
    assert status.last_updated_at is not None and status.last_updated_at.tzinfo is not None
    assert build_index_status(index_path=workspace.root / "missing").last_updated_at is None


def test_search_fails_clearly_when_a_current_manifest_lacks_the_model_version(
    workspace: Workspace,
) -> None:
    workspace.must_index([ALPHA, BRAVO])
    manifest = workspace.manifest()
    del manifest["embedding_model_version"]
    workspace.rewrite_manifest(manifest)

    for mode in ("vector", "hybrid"):
        result = workspace.search("alpha", mode)
        assert result.returncode == 1
        assert result.stdout == ""
        assert "manifest is missing embedding_model_version" in result.stderr

    assert workspace.search("alpha", "keyword").returncode == 0


def test_search_reads_an_older_manifest_using_the_documents_model_version(
    workspace: Workspace,
) -> None:
    workspace.must_index([ALPHA, BRAVO])
    manifest = workspace.manifest()
    for key in ("embedding_model_version", "embedding_model", "manifest_version"):
        del manifest[key]
    workspace.rewrite_manifest(manifest)

    result = workspace.search("alpha", "vector")

    assert result.returncode == 0, result.stderr
    assert ALPHA["chunk_id"] in result.stdout


def test_search_refuses_an_older_index_whose_documents_mix_model_versions(
    workspace: Workspace,
) -> None:
    workspace.must_index([ALPHA, BRAVO])
    manifest = workspace.manifest()
    for key in ("embedding_model_version", "manifest_version", "files_sha256", "files_bytes"):
        del manifest[key]
    workspace.rewrite_manifest(manifest)
    documents_path = workspace.index_dir / "documents.jsonl"
    documents = [json.loads(line) for line in documents_path.read_text().splitlines()]
    documents[1]["metadata"]["embedding_model_version"] = "another-version"
    documents_path.write_text(
        "".join(json.dumps(document, sort_keys=True) + "\n" for document in documents),
        encoding="utf-8",
    )

    result = workspace.search("alpha", "vector")

    assert result.returncode == 1
    assert "more than one embedding_model_version" in result.stderr


def test_status_check_shows_the_deleted_count(workspace: Workspace) -> None:
    workspace.must_index([ALPHA, BRAVO])
    workspace.must_index([ALPHA], "--delete-missing")

    result = subprocess.run(
        [sys.executable, "scripts/check_pipeline_status.py", "--repo-root", str(workspace.root)],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    artifacts = json.loads(result.stdout)["artifacts"]
    vector_index = next(item for item in artifacts if item["name"] == "vector_index")

    assert vector_index["status"] == "ok"
    assert vector_index["details"]["deleted_count"] == 1
    assert "embeddings" not in {item["name"] for item in artifacts}


def test_embed_tool_output_line_separates_every_field(workspace: Workspace) -> None:
    workspace.write_chunks([ALPHA])
    output_path = workspace.root / "embeddings.jsonl"

    result = subprocess.run(
        [
            sys.executable,
            "scripts/embed_chunks.py",
            "--input",
            str(workspace.chunks_path),
            "--output",
            str(output_path),
        ],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert re.fullmatch(
        r"embedded_chunks=1 provider=\S+ model=\S+ version=\S+ dimension=64 output=\S+",
        result.stdout.strip(),
    )

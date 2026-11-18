"""Tests that readiness, index status and the index gauges give one true verdict."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import logging
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
from fastapi import FastAPI
from prometheus_client import CollectorRegistry

from project5_ai import atomic_files
from project5_ai.api import app as app_module
from project5_ai.api.app import build_index_status, build_index_summary, create_app
from project5_ai.api.index_state import (
    INDEX_READ_FAILED_EVENT,
    INDEX_REASON_MESSAGES,
    IndexState,
    read_index_state,
)
from project5_ai.api.metrics import create_api_metrics
from project5_ai.indexing.index_snapshot import resolve_index_snapshot, write_index_snapshot

REPO_ROOT = Path(__file__).resolve().parents[1]
SERVICE_LOGGER_NAME = "project5_ai.api.service"
FAILURE_LOGGER_NAME = "project5_ai.api.failures"
INDEX_LABELS = {"index_name": "project5_local", "backend": "local_numpy"}
QUERY = {"query": "evt_sample_001 product_view", "rerank": False}


def run_script(name: str, *arguments: str) -> None:
    result = subprocess.run(
        [sys.executable, f"scripts/{name}.py", *arguments],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, (name, result.stderr)


@pytest.fixture(scope="module")
def sample_chunks(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Return the chunks of the committed sample, made by the stage scripts."""
    root = tmp_path_factory.mktemp("readiness_chunks")
    extract = root / "source_extracts.jsonl"
    documents = root / "documents.jsonl"
    validated = root / "documents_validated.jsonl"
    chunks = root / "chunks.jsonl"
    run_script("extract_sources", "--mode", "sample", "--output", str(extract))
    run_script("generate_documents", "--input", str(extract), "--output", str(documents))
    run_script("validate_documents", "--input", str(documents), "--output", str(validated))
    run_script("chunk_documents", "--input", str(validated), "--output", str(chunks))
    return chunks


def build_index(chunks: Path, root: Path) -> Path:
    index_dir = root / "vector_index"
    run_script(
        "incremental_index",
        "--chunks",
        str(chunks),
        "--index-dir",
        str(index_dir),
        "--state-dir",
        str(root / "state"),
    )
    return index_dir


@pytest.fixture(scope="module")
def real_index(sample_chunks: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Build a real index from the committed sample through the stage scripts."""
    return build_index(sample_chunks, tmp_path_factory.mktemp("readiness_index"))


def copy_of(real_index: Path, tmp_path: Path) -> Path:
    target = tmp_path / "vector_index"
    shutil.copytree(real_index, target)
    return target


def torn(index_path: Path) -> Path:
    with (index_path / "documents.jsonl").open("a", encoding="utf-8") as file:
        file.write("{}\n")
    return index_path


def unparseable(index_path: Path) -> Path:
    (index_path / "manifest.json").write_text("{not-valid-json", encoding="utf-8")
    return index_path


def without_manifest(index_path: Path) -> Path:
    (index_path / "manifest.json").unlink()
    return index_path


def emptied(index_path: Path) -> Path:
    """Replace the index with a complete one that holds no documents."""
    shutil.rmtree(index_path)
    write_index_snapshot(
        index_path,
        vectors=np.zeros((0, 4), dtype=np.float64),
        document_lines=[],
        manifest={
            "embedding_model": "deterministic-hash-embedding",
            "embedding_model_version": "local-v001",
            "backend_name": "local_numpy",
            "collection_name": "project5_local",
            "dimension": 4,
            "index_version": "local-index-v001",
            "vector_count": 0,
            "vector_dtype": "float64",
        },
    )
    return index_path


def unreadable_statistics(index_path: Path) -> Path:
    """Store term statistics no reader can parse, and make the manifest match them."""
    data = b'{"format_version":1}\n'
    manifest_path = index_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files_sha256"]["term_statistics"] = hashlib.sha256(data).hexdigest()
    manifest["files_bytes"]["term_statistics"] = len(data)
    (index_path / "term_statistics.json").write_bytes(data)
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return index_path


def unchanged(index_path: Path) -> Path:
    return index_path


def removed(index_path: Path) -> Path:
    shutil.rmtree(index_path)
    return index_path


async def _call(app: FastAPI, method: str, path: str, payload: Any) -> httpx.Response:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        if method == "GET":
            return await client.get(path)
        return await client.post(path, json=payload)


def call(app: FastAPI, method: str, path: str, payload: Any = None) -> httpx.Response:
    return asyncio.run(_call(app, method, path, payload))


def app_for(index_path: Path) -> tuple[FastAPI, CollectorRegistry]:
    registry = CollectorRegistry()
    app = create_app(index_path=index_path, api_metrics=create_api_metrics(registry=registry))
    return app, registry


def gauges(registry: CollectorRegistry) -> tuple[str, float | None]:
    """Return the status whose series is 1 and the document count gauge."""
    current = [
        status
        for status in ("ok", "empty", "error")
        if registry.get_sample_value("project5_index_status", {**INDEX_LABELS, "status": status})
        == 1.0
    ]
    assert len(current) == 1
    return current[0], registry.get_sample_value("project5_index_document_count", INDEX_LABELS)


# How the index is damaged, what /ready answers, what /index/status says, and
# what the real search script does with a hybrid search on the same files.
CASES = (
    (unchanged, 200, "ok", "ok", None),
    (emptied, 503, "index_empty", "empty", None),
    (torn, 503, "index_inconsistent", "error", "index_inconsistent"),
    (unreadable_statistics, 503, "index_inconsistent", "error", "index_inconsistent"),
    (removed, 503, "index_missing", "empty", "index_unavailable"),
    (without_manifest, 503, "index_missing", "empty", "index_unavailable"),
    (unparseable, 503, "index_unreadable", "error", "search_failed"),
)


@pytest.mark.parametrize(("damage", "code", "reason", "status", "search_failure"), CASES)
def test_ready_index_status_and_the_gauges_agree_with_the_search_path(
    damage: Any,
    code: int,
    reason: str,
    status: str,
    search_failure: str | None,
    real_index: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.chdir(REPO_ROOT)
    caplog.set_level(logging.WARNING, logger=FAILURE_LOGGER_NAME)
    index_path = damage(copy_of(real_index, tmp_path))
    app, registry = app_for(index_path)

    ready = call(app, "GET", "/ready")
    index_status = call(app, "GET", "/index/status").json()
    summary = call(app, "GET", "/index/summary").json()
    call(app, "GET", "/metrics")
    search = call(app, "POST", "/retrieve", QUERY)
    failures = [
        record.reason for record in caplog.records if record.name == FAILURE_LOGGER_NAME
    ]

    assert ready.status_code == code
    assert ready.json() == {
        "status": "ready" if code == 200 else "not_ready",
        "reason": reason,
        "message": INDEX_REASON_MESSAGES[reason],
    }
    assert index_status["status"] == summary["status"] == status
    assert gauges(registry) == (status, float(index_status["document_count"]))
    assert (index_status["document_count"] > 0) is (code == 200)
    if search_failure is None:
        assert search.status_code == 200
        assert failures == []
        assert (search.json()["total_results"] > 0) is (code == 200)
    else:
        assert search.status_code == 503
        assert failures == [search_failure]


def test_statistics_that_match_their_hash_but_cannot_be_parsed_get_the_verdict_of_the_search(
    real_index: Path,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger=SERVICE_LOGGER_NAME)
    index_path = unreadable_statistics(copy_of(real_index, tmp_path))
    app, registry = app_for(index_path)
    resolved = resolve_index_snapshot(index_path)

    answers = []
    for _round in range(3):
        ready = call(app, "GET", "/ready")
        index_status = call(app, "GET", "/index/status").json()
        summary = call(app, "GET", "/index/summary").json()
        call(app, "GET", "/metrics")
        answers.append(
            (
                ready.status_code,
                ready.json()["reason"],
                index_status["status"],
                index_status["document_count"],
                summary["status"],
                gauges(registry),
            )
        )
    search = subprocess.run(
        [
            sys.executable,
            "scripts/search_vector_index.py",
            "--index-dir",
            str(index_path),
            "--query",
            QUERY["query"],
            "--mode",
            "hybrid",
        ],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    records = [record for record in caplog.records if record.name == SERVICE_LOGGER_NAME]
    state = read_index_state(index_path)

    # The files match the manifest: only parsing the statistics shows the fault.
    assert resolved is not None and resolved.verified
    assert resolved.term_statistics_path == index_path / "term_statistics.json"
    assert answers == [(503, "index_inconsistent", "error", 0, "error", ("error", 0.0))] * 3
    assert (search.returncode, search.stdout) == (4, "")
    assert "is inconsistent" in search.stderr
    assert (state.status, state.reason, state.document_count) == (
        "error",
        "index_inconsistent",
        0,
    )
    assert len(records) == 1
    assert records[0].event == INDEX_READ_FAILED_EVENT
    assert (records[0].reason, records[0].error_class) == (
        "index_inconsistent",
        "IndexSnapshotError",
    )
    text = json.dumps(records[0].__dict__, default=str)
    assert str(tmp_path) not in text
    assert "Refusing" not in text
    assert "format_version" not in text


def test_a_not_ready_answer_carries_no_path_and_no_error_text(
    real_index: Path,
    tmp_path: Path,
) -> None:
    index_path = torn(copy_of(real_index, tmp_path))
    app, _registry = app_for(index_path)

    texts = [call(app, "GET", path).text for path in ("/ready", "/index/status", "/index/summary")]

    for text in texts:
        assert str(tmp_path) not in text
        assert "vector_index" not in text
        assert "Refusing" not in text
        assert "IndexSnapshotError" not in text
    assert set(INDEX_REASON_MESSAGES) == {
        "ok",
        "index_missing",
        "index_empty",
        "index_inconsistent",
        "index_unreadable",
    }
    assert all("/" not in message for message in INDEX_REASON_MESSAGES.values())


def test_the_index_is_read_once_per_change_whoever_asks(
    real_index: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    index_path = copy_of(real_index, tmp_path)
    reads: list[IndexState] = []

    def counting(path: Path) -> IndexState:
        reads.append(read_index_state(path))
        return reads[-1]

    monkeypatch.setattr(app_module, "read_index_state", counting)
    app, registry = app_for(index_path)

    def ask_everyone() -> tuple[int, str, str, tuple[str, float | None]]:
        ready = call(app, "GET", "/ready")
        index_status = call(app, "GET", "/index/status").json()["status"]
        summary = call(app, "GET", "/index/summary").json()["status"]
        call(app, "GET", "/metrics")
        return ready.status_code, index_status, summary, gauges(registry)

    before = [ask_everyone() for _round in range(3)]
    reads_before = len(reads)
    torn(index_path)
    after = [ask_everyone() for _round in range(3)]

    document_count = float(reads[0].document_count)
    assert document_count > 0
    assert before == [(200, "ok", "ok", ("ok", document_count))] * 3
    assert after == [(503, "error", "error", ("error", 0.0))] * 3
    assert (reads_before, len(reads)) == (1, 2)


def test_ready_and_health_are_plain_routes_and_health_never_reads_the_index(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refuse(path: Path) -> IndexState:
        raise AssertionError("the health route must not read the index")

    monkeypatch.setattr(app_module, "read_index_state", refuse)
    app, _registry = app_for(tmp_path / "vector_index")
    routes = {getattr(route, "path", None): route for route in app.routes}

    health = call(app, "GET", "/health")
    paths = call(app, "GET", "/openapi.json").json()["paths"]

    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert not inspect.iscoroutinefunction(routes["/ready"].endpoint)
    assert not inspect.iscoroutinefunction(routes["/health"].endpoint)
    assert sorted(paths["/ready"]["get"]["responses"]) == ["200", "503"]


def test_a_reader_that_raises_makes_every_route_answer_and_none_of_them_fail(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken(path: Path) -> IndexState:
        raise RuntimeError("zzbroken reader at /zzsecret/path")

    monkeypatch.setattr(app_module, "read_index_state", broken)
    app, registry = app_for(tmp_path / "vector_index")

    ready = call(app, "GET", "/ready")
    index_status = call(app, "GET", "/index/status")
    summary = call(app, "GET", "/index/summary")
    metrics = call(app, "GET", "/metrics")

    assert (ready.status_code, ready.json()["reason"]) == (503, "index_unreadable")
    assert (index_status.status_code, index_status.json()["status"]) == (200, "error")
    assert (summary.status_code, summary.json()["status"]) == (200, "error")
    assert metrics.status_code == 200
    assert gauges(registry) == ("error", 0.0)
    assert "zz" not in ready.text + index_status.text + summary.text + metrics.text


def test_an_index_that_cannot_be_read_is_logged_once_per_change(
    real_index: Path,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger=SERVICE_LOGGER_NAME)
    index_path = copy_of(real_index, tmp_path)
    app, _registry = app_for(index_path)

    def lines() -> list[logging.LogRecord]:
        return [record for record in caplog.records if record.name == SERVICE_LOGGER_NAME]

    def ask_everyone() -> None:
        for path in ("/ready", "/index/status", "/index/summary", "/metrics", "/ready"):
            call(app, "GET", path)

    ask_everyone()
    while_ok = len(lines())
    torn(index_path)
    ask_everyone()
    ask_everyone()
    while_torn = len(lines())
    unparseable(index_path)
    ask_everyone()
    records = lines()

    assert (while_ok, while_torn, len(records)) == (0, 1, 2)
    assert [record.levelno for record in records] == [logging.ERROR, logging.ERROR]
    assert [record.getMessage() for record in records] == ["index read failed"] * 2
    assert [record.event for record in records] == [INDEX_READ_FAILED_EVENT] * 2
    assert INDEX_READ_FAILED_EVENT == "index.read_failed"
    assert [(record.reason, record.error_class) for record in records] == [
        ("index_inconsistent", "IndexSnapshotError"),
        ("index_unreadable", "JSONDecodeError"),
    ]
    for record in records:
        text = json.dumps(record.__dict__, default=str)
        assert str(tmp_path) not in text
        assert "Refusing" not in text
        assert "Expecting" not in text
        assert record.exc_info is None


def test_the_log_line_of_a_reader_that_raises_has_the_class_and_not_the_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    def broken(path: Path) -> IndexState:
        raise RuntimeError("zzbroken reader at /zzsecret/path")

    caplog.set_level(logging.INFO, logger=SERVICE_LOGGER_NAME)
    monkeypatch.setattr(app_module, "read_index_state", broken)
    app, _registry = app_for(tmp_path / "vector_index")

    for _probe in range(4):
        call(app, "GET", "/ready")
    records = [record for record in caplog.records if record.name == SERVICE_LOGGER_NAME]

    assert len(records) == 1
    assert (records[0].reason, records[0].error_class) == ("index_unreadable", "RuntimeError")
    assert "zz" not in json.dumps(records[0].__dict__, default=str)


def test_no_line_is_logged_for_an_index_that_is_missing_or_empty(
    real_index: Path,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger=SERVICE_LOGGER_NAME)
    index_path = copy_of(real_index, tmp_path)
    app, _registry = app_for(index_path)

    codes = [call(app, "GET", "/ready").status_code]
    emptied(index_path)
    codes.append(call(app, "GET", "/ready").status_code)
    removed(index_path)
    codes.append(call(app, "GET", "/ready").status_code)

    assert codes == [200, 503, 503]
    assert [record for record in caplog.records if record.name == SERVICE_LOGGER_NAME] == []


def test_the_builders_give_the_same_verdict_without_an_app(
    real_index: Path,
    tmp_path: Path,
) -> None:
    index_path = copy_of(real_index, tmp_path)

    ok = (build_index_status(index_path=index_path), build_index_summary(index_path=index_path))
    unparseable(index_path)
    bad = (build_index_status(index_path=index_path), build_index_summary(index_path=index_path))

    assert (ok[0].status, ok[1].status) == ("ok", "ok")
    assert ok[0].document_count == ok[1].document_count == ok[1].vector_count > 0
    assert ok[0].last_updated_at is not None
    assert (bad[0].status, bad[1].status) == ("error", "error")
    assert (bad[0].document_count, bad[1].document_count, bad[1].vector_count) == (0, 0, 0)
    assert bad[0].last_updated_at is None


def test_an_index_without_its_vectors_file_is_not_reported_as_ok(tmp_path: Path) -> None:
    index_path = tmp_path / "vector_index"
    index_path.mkdir()
    (index_path / "documents.jsonl").write_text("{\"document_id\": \"chunk_001\"}\n")
    (index_path / "manifest.json").write_text(
        json.dumps({"files": {"vectors": "vectors.npy", "documents": "documents.jsonl"}})
    )

    without_vectors = read_index_state(index_path)
    (index_path / "vectors.npy").write_bytes(b"vectors")
    with_vectors = read_index_state(index_path)

    assert (without_vectors.status, without_vectors.reason, without_vectors.error_class) == (
        "error",
        "index_unreadable",
        "FileNotFoundError",
    )
    assert (with_vectors.status, with_vectors.reason) == ("ok", "ok")
    assert with_vectors.document_count == 1


def test_the_manifest_records_the_file_name_of_its_input_and_no_directory(
    sample_chunks: Path,
    real_index: Path,
    tmp_path: Path,
) -> None:
    elsewhere = tmp_path / "another" / "place"
    elsewhere.mkdir(parents=True)
    moved_chunks = elsewhere / "chunks.jsonl"
    shutil.copyfile(sample_chunks, moved_chunks)

    first = json.loads((real_index / "manifest.json").read_text(encoding="utf-8"))
    second_index = build_index(moved_chunks, elsewhere)
    second = json.loads((second_index / "manifest.json").read_text(encoding="utf-8"))

    assert first["source_input"] == second["source_input"] == "chunks.jsonl"
    assert first["input_sha256"] == second["input_sha256"]
    assert first["files_sha256"] == second["files_sha256"]
    assert second["files_sha256"]["documents"] == hashlib.sha256(
        (second_index / "documents.jsonl").read_bytes()
    ).hexdigest()
    for manifest_path in (real_index / "manifest.json", second_index / "manifest.json"):
        text = manifest_path.read_text(encoding="utf-8")
        assert str(tmp_path) not in text
        assert str(sample_chunks.parent) not in text


def test_the_extraction_summary_is_replaced_whole_or_not_at_all(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(REPO_ROOT))
    from scripts.extract_sources import write_summary_json

    summary_path = tmp_path / "out" / "summary.json"
    write_summary_json({"records": 1}, summary_path)
    first = summary_path.read_text(encoding="utf-8")

    def crash_before_the_rename(step: str) -> None:
        if step.endswith(":written"):
            raise RuntimeError("stopped before the rename")

    monkeypatch.setattr(atomic_files, "_checkpoint_hook", crash_before_the_rename)
    with pytest.raises(RuntimeError, match="stopped before the rename"):
        write_summary_json({"records": 2, "more": "x" * 10_000}, summary_path)
    monkeypatch.setattr(atomic_files, "_checkpoint_hook", None)
    after_crash = summary_path.read_text(encoding="utf-8")
    write_summary_json({"records": 3}, summary_path)

    assert first == "{\n  \"records\": 1\n}\n"
    assert after_crash == first
    assert json.loads(summary_path.read_text(encoding="utf-8")) == {"records": 3}

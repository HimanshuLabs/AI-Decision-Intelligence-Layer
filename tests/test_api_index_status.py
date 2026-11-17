"""Tests for the API index status endpoint."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
from fastapi import FastAPI

from project5_ai.api.app import build_index_status, create_app


async def async_get(app: FastAPI, path: str) -> httpx.Response:
    """Execute an ASGI GET request without Starlette TestClient."""
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://testserver",
    ) as client:
        return await client.get(path)


def get(app: FastAPI, path: str) -> httpx.Response:
    """Execute an ASGI GET request from a synchronous test."""
    return asyncio.run(async_get(app, path))


def write_jsonl(path: Path, records: list[dict]) -> None:
    """Write records to a JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(record, sort_keys=True) + "\n" for record in records),
        encoding="utf-8",
    )


def write_manifest_and_vectors(index_path: Path) -> None:
    """Add what makes the documents file an index the search script accepts."""
    (index_path / "vectors.npy").write_bytes(b"vectors")
    (index_path / "manifest.json").write_text(
        json.dumps({"files": {"documents": "documents.jsonl", "vectors": "vectors.npy"}}),
        encoding="utf-8",
    )


def test_documents_without_a_manifest_are_not_an_index(tmp_path: Path) -> None:
    index_path = tmp_path / "vector_index"
    write_jsonl(index_path / "documents.jsonl", [{"document_id": "chunk_001"}])

    status = build_index_status(index_path=index_path)

    assert (status.status, status.document_count) == ("empty", 0)


def test_build_index_status_reports_empty_when_index_is_missing(tmp_path: Path) -> None:
    index_path = tmp_path / "missing_index"

    status = build_index_status(index_path=index_path)

    assert status.status == "empty"
    assert status.index_name == "project5_local"
    assert status.backend == "local_numpy"
    assert not hasattr(status, "index_path")
    assert status.document_count == 0
    assert status.embedding_model is None
    assert status.embedding_model_version is None


def test_build_index_status_counts_documents_and_embedding_metadata(tmp_path: Path) -> None:
    index_path = tmp_path / "vector_index"
    write_jsonl(
        index_path / "documents.jsonl",
        [
            {
                "document_id": "chunk_001",
                "metadata": {
                    "embedding_model": "deterministic-hash-embedding",
                    "embedding_model_version": "local-v001",
                },
            },
            {
                "document_id": "chunk_002",
                "metadata": {
                    "embedding_model": "deterministic-hash-embedding",
                    "embedding_model_version": "local-v001",
                },
            },
        ],
    )
    write_manifest_and_vectors(index_path)

    status = build_index_status(index_path=index_path)

    assert status.status == "ok"
    assert status.document_count == 2
    assert status.embedding_model == "deterministic-hash-embedding"
    assert status.embedding_model_version == "local-v001"


def test_index_status_endpoint_returns_empty_status_for_missing_index(tmp_path: Path) -> None:
    app = create_app(index_path=tmp_path / "missing_index")

    response = get(app, "/index/status")

    assert response.status_code == 200
    assert response.json() == {
        "status": "empty",
        "index_name": "project5_local",
        "backend": "local_numpy",
        "document_count": 0,
        "embedding_model": None,
        "embedding_model_version": None,
        "last_updated_at": None,
    }


def test_index_status_endpoint_returns_local_index_status(tmp_path: Path) -> None:
    index_path = tmp_path / "vector_index"
    write_jsonl(
        index_path / "documents.jsonl",
        [
            {
                "document_id": "chunk_001",
                "metadata": {
                    "embedding_model": "deterministic-hash-embedding",
                    "embedding_model_version": "local-v001",
                },
            },
        ],
    )
    write_manifest_and_vectors(index_path)
    app = create_app(index_path=index_path)

    response = get(app, "/index/status")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "index_name": "project5_local",
        "backend": "local_numpy",
        "document_count": 1,
        "embedding_model": "deterministic-hash-embedding",
        "embedding_model_version": "local-v001",
        "last_updated_at": None,
    }


def test_openapi_schema_includes_index_status_endpoint(tmp_path: Path) -> None:
    app = create_app(index_path=tmp_path / "vector_index")

    response = get(app, "/openapi.json")

    assert response.status_code == 200
    assert "/index/status" in response.json()["paths"]

"""Tests for the browser-safe vector-index summary endpoint."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
from fastapi import FastAPI

from project5_ai.api.app import build_index_summary, create_app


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


def write_json(path: Path, payload: dict) -> None:
    """Write one JSON artifact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, sort_keys=True),
        encoding="utf-8",
    )


def write_jsonl(path: Path, records: list[dict]) -> None:
    """Write JSONL index documents."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(record, sort_keys=True) + "\n" for record in records),
        encoding="utf-8",
    )


def test_index_summary_returns_empty_safe_defaults_for_missing_index(
    tmp_path: Path,
) -> None:
    summary = build_index_summary(index_path=tmp_path / "missing_index")

    assert summary.status == "empty"
    assert summary.document_count == 0
    assert summary.vector_count == 0
    assert summary.embedding_dimension is None
    assert summary.high_watermark_count == 0
    assert summary.high_watermarks == {}
    assert "index_path" not in summary.model_dump()


def test_index_summary_returns_safe_manifest_and_watermark_metadata(
    tmp_path: Path,
) -> None:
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
    write_json(
        index_path / "manifest.json",
        {
            "backend_name": "local_numpy",
            "collection_name": "project5_local",
            "dimension": 64,
            "files": {
                "documents": "documents.jsonl",
                "vectors": "vectors.npy",
            },
            "index_version": "local-index-v001",
            "input_sha256": "a" * 64,
            "source_input": "/sensitive/local/path/chunks.jsonl",
            "updated_at": "2026-06-24T08:35:11.786877+00:00",
            "vector_count": 2,
            "vector_dtype": "float64",
        },
    )
    write_json(
        tmp_path / "state" / "watermarks.json",
        {
            "documents": {
                "chunk_001": {
                    "source_record_id": "evt_sample_001",
                },
            },
            "high_watermarks": {
                "project1.local_file.events_sample": "2026-06-24T08:35:03.948791+00:00",
            },
            "index_version": "local-index-v001",
            "schema_version": "index_watermark_state_v001",
            "updated_at": "2026-06-24T08:35:11.787041+00:00",
        },
    )

    (index_path / "vectors.npy").write_bytes(b"vectors")

    summary = build_index_summary(index_path=index_path)
    payload = summary.model_dump()

    assert summary.status == "ok"
    assert summary.collection_name == "project5_local"
    assert summary.index_version == "local-index-v001"
    assert summary.document_count == 2
    assert summary.vector_count == 2
    assert summary.embedding_dimension == 64
    assert summary.vector_dtype == "float64"
    assert summary.embedding_model == "deterministic-hash-embedding"
    assert summary.embedding_model_version == "local-v001"
    assert summary.input_sha256 == "a" * 64
    assert summary.high_watermark_count == 1
    assert summary.high_watermarks == {
        "project1.local_file.events_sample": "2026-06-24T08:35:03.948791+00:00",
    }

    for forbidden_key in (
        "index_path",
        "source_input",
        "files",
        "documents",
        "vectors",
    ):
        assert forbidden_key not in payload


def test_index_summary_reports_an_error_for_an_unparseable_manifest(tmp_path: Path) -> None:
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
    (index_path / "manifest.json").write_text("{not-valid-json", encoding="utf-8")
    watermark_path = tmp_path / "state" / "watermarks.json"
    watermark_path.parent.mkdir(parents=True, exist_ok=True)
    watermark_path.write_text("{not-valid-json", encoding="utf-8")

    summary = build_index_summary(index_path=index_path)

    assert summary.status == "error"
    assert summary.document_count == 0
    assert summary.vector_count == 0
    assert summary.high_watermarks == {}


def test_index_summary_endpoint_excludes_browser_unsafe_fields(tmp_path: Path) -> None:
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
    write_json(
        index_path / "manifest.json",
        {
            "collection_name": "project5_local",
            "dimension": 64,
            "index_version": "local-index-v001",
            "files": {"documents": "documents.jsonl", "vectors": "vectors.npy"},
            "source_input": "/private/path/chunks.jsonl",
            "vector_count": 1,
            "vector_dtype": "float64",
        },
    )

    (index_path / "vectors.npy").write_bytes(b"vectors")
    app = create_app(index_path=index_path)
    response = get(app, "/index/summary")

    assert response.status_code == 200

    payload = response.json()

    assert payload["status"] == "ok"
    assert payload["document_count"] == 1
    assert payload["vector_count"] == 1

    for forbidden_key in (
        "index_path",
        "source_input",
        "files",
        "documents",
        "vectors",
    ):
        assert forbidden_key not in payload


def test_openapi_schema_includes_index_summary_endpoint(tmp_path: Path) -> None:
    app = create_app(index_path=tmp_path / "vector_index")

    response = get(app, "/openapi.json")

    assert response.status_code == 200
    assert "/index/summary" in response.json()["paths"]
    assert "IndexSummaryResponse" in response.json()["components"]["schemas"]

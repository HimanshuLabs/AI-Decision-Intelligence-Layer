"""Tests for local API Docker runtime documentation."""

from pathlib import Path

DOC_PATH = Path("docs/docker_api_runtime.md")


def test_docker_api_runtime_doc_exists() -> None:
    assert DOC_PATH.exists()


def test_docker_api_runtime_doc_names_core_files() -> None:
    text = DOC_PATH.read_text(encoding="utf-8")

    required = {
        "Dockerfile",
        ".dockerignore",
        "docker-compose.api.yml",
        "project5-rag-api:local",
        "project5-rag-api-local",
        "127.0.0.1:8005",
    }

    missing = sorted(item for item in required if item not in text)

    assert missing == []


def test_docker_api_runtime_doc_states_runtime_scope() -> None:
    text = DOC_PATH.read_text(encoding="utf-8").lower()

    required = {
        "airflow containerization",
        "postgresql containerization",
        "ollama containerization",
        "prometheus or grafana containerization",
        "cloud deployment",
        "kubernetes deployment",
    }

    missing = sorted(item for item in required if item not in text)

    assert missing == []


def test_docker_api_runtime_doc_documents_read_only_vector_index_mount() -> None:
    text = DOC_PATH.read_text(encoding="utf-8").lower()

    required = {
        "./data/generated/vector_index",
        "/app/data/generated/vector_index",
        "./data/generated/state",
        "/app/data/generated/state",
        "read-only",
        "generated retrieval artifacts are not baked into the image",
    }

    missing = sorted(item for item in required if item not in text)

    assert missing == []


def test_docker_api_runtime_doc_documents_required_runtime_files() -> None:
    text = DOC_PATH.read_text(encoding="utf-8")

    required = {
        "scripts/search_vector_index.py",
        "config/prompts.yaml",
        "not the whole `scripts/` directory",
        "not the whole config directory",
    }

    missing = sorted(item for item in required if item not in text)

    assert missing == []


def test_docker_api_runtime_doc_documents_validated_endpoints() -> None:
    text = DOC_PATH.read_text(encoding="utf-8")

    required = {
        "/console",
        "/health",
        "/docs",
        "/index/status",
        "/index/summary",
        "/retrieve",
        "/answer",
        "/metrics",
        "provider_name=mock",
    }

    missing = sorted(item for item in required if item not in text)

    assert missing == []

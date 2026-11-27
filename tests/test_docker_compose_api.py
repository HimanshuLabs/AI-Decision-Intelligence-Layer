"""Tests for the local AI-Decision-Intelligence-Layer API Docker Compose service."""

from __future__ import annotations

from pathlib import Path

COMPOSE_FILE = Path("docker-compose.api.yml")


def test_api_compose_file_exists() -> None:
    assert COMPOSE_FILE.exists()


def test_api_compose_uses_project_api_image_and_dockerfile() -> None:
    text = COMPOSE_FILE.read_text(encoding="utf-8")

    assert "name: project5-api-local" in text
    assert "api:" in text
    assert "image: project5-rag-api:local" in text
    assert "dockerfile: Dockerfile" in text
    assert "container_name: project5-rag-api-local" in text


def test_api_compose_binds_only_project5_api_port() -> None:
    text = COMPOSE_FILE.read_text(encoding="utf-8")

    assert '"127.0.0.1:8005:8005"' in text
    assert "8085" not in text
    assert "9095" not in text
    assert "3005" not in text
    assert "5436" not in text


def test_api_compose_mounts_index_and_watermark_state_read_only() -> None:
    text = COMPOSE_FILE.read_text(encoding="utf-8")

    assert "source: ./data/generated/vector_index" in text
    assert "target: /app/data/generated/vector_index" in text
    assert "source: ./data/generated/state" in text
    assert "target: /app/data/generated/state" in text
    assert text.count("read_only: true") >= 3


def test_api_compose_does_not_define_non_api_runtime_services() -> None:
    text = COMPOSE_FILE.read_text(encoding="utf-8").lower()

    forbidden_fragments = {
        "airflow",
        "postgres",
        "prometheus",
        "grafana",
        "ollama",
        "pgvector",
    }

    present = sorted(fragment for fragment in forbidden_fragments if fragment in text)

    assert present == []


def test_api_compose_uses_basic_container_hardening() -> None:
    text = COMPOSE_FILE.read_text(encoding="utf-8")

    assert "read_only: true" in text
    assert "tmpfs:" in text
    assert "- /tmp" in text
    assert "no-new-privileges:true" in text
    assert 'restart: "no"' in text


def test_api_compose_mounts_single_watermark_state_directory() -> None:
    text = COMPOSE_FILE.read_text(encoding="utf-8")

    assert text.count("source: ./data/generated/state") == 1
    assert text.count("target: /app/data/generated/state") == 1

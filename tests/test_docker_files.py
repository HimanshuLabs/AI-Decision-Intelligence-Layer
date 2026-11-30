"""Tests for AI-Decision-Intelligence-Layer Docker packaging files."""

from __future__ import annotations

from pathlib import Path

DOCKERIGNORE = Path(".dockerignore")
DOCKERFILE = Path("Dockerfile")


def test_dockerignore_exists_and_excludes_local_runtime_poison() -> None:
    text = DOCKERIGNORE.read_text(encoding="utf-8")

    required_patterns = {
        ".venv/",
        ".venv-airflow/",
        ".airflow-local/",
        "data/generated/",
        "logs/",
        ".env",
        ".env.*",
        "__pycache__/",
        ".pytest_cache/",
        ".ruff_cache/",
        "*.egg-info/",
        "airflow.db",
        "standalone_admin_password.txt",
    }

    missing = sorted(pattern for pattern in required_patterns if pattern not in text)

    assert missing == []


def test_dockerignore_keeps_env_example_available() -> None:
    text = DOCKERIGNORE.read_text(encoding="utf-8")

    assert "!.env.example" in text


def test_dockerfile_uses_project_api_entrypoint() -> None:
    text = DOCKERFILE.read_text(encoding="utf-8")

    assert "FROM python:3.14-slim" in text
    assert "WORKDIR /app" in text
    assert "COPY pyproject.toml README.md constraints.txt ./" in text
    assert "COPY src ./src" in text
    assert "RUN mkdir -p scripts config" in text
    assert "COPY scripts/search_vector_index.py ./scripts/search_vector_index.py" in text
    assert "COPY config/prompts.yaml ./config/prompts.yaml" in text
    assert "python -m pip install --no-cache-dir --constraint constraints.txt ." in text
    assert "EXPOSE 8005" in text
    assert "project5_ai.api.app:app" in text
    assert '--host", "0.0.0.0"' in text
    assert '--port", "8005"' in text


def test_dockerfile_does_not_copy_generated_or_airflow_runtime_directories() -> None:
    text = DOCKERFILE.read_text(encoding="utf-8")

    forbidden_fragments = {
        "COPY . .",
        "COPY scripts ./scripts",
        "COPY config ./config",
        "data/generated",
        ".venv",
        ".venv-airflow",
        ".airflow-local",
        "airflow.db",
        ".env",
    }

    present = sorted(fragment for fragment in forbidden_fragments if fragment in text)

    assert present == []

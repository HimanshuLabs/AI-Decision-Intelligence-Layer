"""The API image runs as a non-root user, names its revision and pins its base and tools."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = REPO_ROOT / "Dockerfile"
DOCKER_DOC = REPO_ROOT / "docs" / "docker_api_runtime.md"
PYPROJECT = REPO_ROOT / "pyproject.toml"


def instructions() -> list[str]:
    """Return the Dockerfile instructions, with continued lines joined."""
    text = DOCKERFILE.read_text(encoding="utf-8").replace("\\\n", " ")
    return [line.strip() for line in text.splitlines() if line.strip()]


def test_the_base_image_is_pinned_by_digest() -> None:
    first = instructions()[0]

    assert re.fullmatch(r"FROM python:3\.14-slim@sha256:[0-9a-f]{64}", first)


def test_the_image_runs_as_uid_10001_after_the_install() -> None:
    lines = instructions()
    install = lines.index("RUN python -m pip install --no-cache-dir --constraint constraints.txt .")

    assert lines.count("USER 10001") == 1
    user = lines.index("USER 10001")
    assert install < user < lines.index("EXPOSE 8005")
    assert "RUN useradd --system --uid 10001 --no-create-home app" in lines[install:user]


def test_the_image_is_labelled_with_its_revision_and_source() -> None:
    lines = instructions()
    label = next(line for line in lines if line.startswith("LABEL "))

    assert "ARG REVISION=unknown" in lines
    assert lines.index("ARG REVISION=unknown") < lines.index(label)
    assert "org.opencontainers.image.revision=$REVISION" in label
    assert (
        "org.opencontainers.image.source="
        "https://github.com/HimanshuLabs/AI-Decision-Intelligence-Layer"
    ) in label


def test_the_documented_build_passes_the_revision() -> None:
    text = DOCKER_DOC.read_text(encoding="utf-8")

    assert (
        'docker compose -f docker-compose.api.yml build --build-arg '
        'REVISION="$(git rev-parse --short HEAD)" api'
    ) in text


def test_the_dev_tools_are_pinned_exactly() -> None:
    project = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]
    dev = project["optional-dependencies"]["dev"]

    assert "pytest==9.2.0" in dev
    assert "ruff==0.17.6" in dev

"""The runtime dependencies are installed at the exact versions of constraints.txt.

constraints.txt pins every runtime package as name==version. The Dockerfile and
the app-validation job of the workflow install with --constraint constraints.txt,
so a rebuild of the same commit installs the same versions.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CONSTRAINTS = REPO_ROOT / "constraints.txt"
DOCKERFILE = REPO_ROOT / "Dockerfile"
PYPROJECT = REPO_ROOT / "pyproject.toml"
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "project5-validation.yml"

PIN = re.compile(r"([A-Za-z0-9][A-Za-z0-9._-]*)==[0-9]+(?:\.[0-9]+)*")
REQUIREMENT_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
IMAGE_INSTALL = "RUN python -m pip install --no-cache-dir --constraint constraints.txt ."
WORKFLOW_INSTALL = 'python -m pip install -e ".[dev]" --constraint constraints.txt'


def normalise(name: str) -> str:
    """Return the name in lower case, with _ and . as -."""
    return re.sub(r"[_.]", "-", name.lower())


def pinned_names() -> list[str]:
    """Return the normalised name of every pin; fail on a line that is not name==version."""
    names: list[str] = []
    lines = CONSTRAINTS.read_text(encoding="utf-8").splitlines()
    for number, line in enumerate(lines, start=1):
        if line.startswith("#"):
            continue
        pin = PIN.fullmatch(line)
        assert pin is not None, f"constraints.txt:{number} is not name==version: {line!r}"
        names.append(normalise(pin.group(1)))
    return names


def runtime_dependency_names() -> list[str]:
    """Return the normalised names of [project].dependencies, without extras or ranges."""
    project = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]
    names: list[str] = []
    for requirement in project["dependencies"]:
        name = REQUIREMENT_NAME.match(requirement)
        assert name is not None, requirement
        names.append(normalise(name.group(0)))
    return names


def dockerfile_instructions() -> list[str]:
    """Return the Dockerfile instructions, with continued lines joined."""
    text = DOCKERFILE.read_text(encoding="utf-8").replace("\\\n", " ")
    return [line.strip() for line in text.splitlines() if line.strip()]


def app_validation_job() -> list[str]:
    """Return the lines of the app-validation job of the workflow, stripped."""
    lines = WORKFLOW.read_text(encoding="utf-8").splitlines()
    job: list[str] = []
    for line in lines[lines.index("  app-validation:") + 1 :]:
        if re.fullmatch(r"  [A-Za-z0-9_-]+:", line):
            break
        job.append(line.strip())
    return job


def test_every_line_of_the_constraints_file_is_one_exact_pin() -> None:
    assert CONSTRAINTS.is_file()

    names = pinned_names()

    assert names
    assert sorted({name for name in names if names.count(name) > 1}) == []


def test_every_runtime_dependency_is_pinned() -> None:
    pinned = set(pinned_names())

    assert sorted(name for name in runtime_dependency_names() if name not in pinned) == []


def test_the_image_install_is_constrained_and_the_file_is_copied_before_it() -> None:
    lines = dockerfile_instructions()
    installs = [
        line
        for line in lines
        if line.startswith("RUN ") and "pip install" in line and line.split()[-1] == "."
    ]
    copies = [
        index
        for index, line in enumerate(lines)
        if line.startswith("COPY ") and "constraints.txt" in line.split()[1:-1]
    ]

    assert installs == [IMAGE_INSTALL]
    assert copies
    assert copies[0] < lines.index(IMAGE_INSTALL)


def test_the_app_validation_job_installs_with_the_constraints_file() -> None:
    installs = [line for line in app_validation_job() if ".[dev]" in line]

    assert installs == [WORKFLOW_INSTALL]

"""Static contract tests for the optional Ollama component of the API pod.

The component adds Ollama as a second container of the API pod, so the API
reaches it on loopback. The base manifests stay without it.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import yaml

from project5_ai.llm.ollama_provider import OLLAMA_DEFAULT_BASE_URL, OLLAMA_PRIMARY_MODEL

COMPONENT = Path("k8s/components/ollama-sidecar/kustomization.yaml")
BASE_DIR = Path("k8s/base")
DOCKERFILE = Path("docker/ollama/Dockerfile")
BUILD_SCRIPT = Path("scripts/build_ollama_image.sh")
IMAGE = "project5-ollama:llama3.2-3b"


def component() -> dict[str, Any]:
    return yaml.safe_load(COMPONENT.read_text(encoding="utf-8"))


def operations() -> list[dict[str, Any]]:
    (patch,) = component()["patches"]
    assert patch["target"] == {"kind": "Deployment", "name": "project5-rag-api"}
    return yaml.safe_load(patch["patch"])


def patched_deployment() -> dict[str, Any]:
    """Apply the component's JSON patch (append operations only) to the base deployment."""
    deployment = yaml.safe_load((BASE_DIR / "deployment.yaml").read_text(encoding="utf-8"))
    patched = copy.deepcopy(deployment)
    for operation in operations():
        assert operation["op"] == "add"
        assert operation["path"].endswith("/-")
        target: Any = patched
        for part in operation["path"].strip("/").split("/")[:-1]:
            target = target[part]
        assert isinstance(target, list)
        target.append(operation["value"])
    return patched


def ollama_container() -> dict[str, Any]:
    containers = patched_deployment()["spec"]["template"]["spec"]["containers"]
    assert [container["name"] for container in containers] == ["api", "ollama"]
    return containers[1]


def env(container: dict[str, Any]) -> dict[str, str]:
    return {item["name"]: item["value"] for item in container.get("env", [])}


def test_component_is_a_kustomize_component() -> None:
    assert component()["kind"] == "Component"
    assert component()["apiVersion"] == "kustomize.config.k8s.io/v1alpha1"


def test_ollama_listens_on_the_loopback_address_the_api_uses() -> None:
    address = urlsplit(OLLAMA_DEFAULT_BASE_URL)
    container = ollama_container()

    assert env(container)["OLLAMA_HOST"] == f"{address.hostname}:{address.port}"
    assert address.hostname == "127.0.0.1"
    assert "ports" not in container


def test_ollama_answers_one_request_at_a_time_with_one_model() -> None:
    variables = env(ollama_container())
    recipe = DOCKERFILE.read_text(encoding="utf-8")

    assert variables["OLLAMA_NUM_PARALLEL"] == "1"
    assert variables["OLLAMA_MAX_LOADED_MODELS"] == "1"
    assert "OLLAMA_NUM_PARALLEL=1" in recipe
    assert "OLLAMA_MAX_LOADED_MODELS=1" in recipe


def test_the_model_runner_keeps_no_cache_of_past_prompts() -> None:
    assert env(ollama_container())["LLAMA_ARG_CACHE_RAM"] == "0"
    assert "LLAMA_ARG_CACHE_RAM=0" in DOCKERFILE.read_text(encoding="utf-8")


def test_ollama_uses_the_local_image_with_the_api_model() -> None:
    container = ollama_container()

    assert container["image"] == IMAGE
    assert container["imagePullPolicy"] == "Never"
    assert IMAGE.split(":")[1] == OLLAMA_PRIMARY_MODEL.replace(":", "-")


def test_ollama_never_takes_the_api_out_of_service() -> None:
    container = ollama_container()

    assert "readinessProbe" not in container
    assert "startupProbe" not in container
    assert container["livenessProbe"]["exec"]["command"] == ["ollama", "list"]


def test_ollama_runs_unprivileged_on_a_read_only_root() -> None:
    security = ollama_container()["securityContext"]

    assert security["runAsUser"] == 10001
    assert security["runAsNonRoot"] is True
    assert security["readOnlyRootFilesystem"] is True
    assert security["allowPrivilegeEscalation"] is False
    assert security["capabilities"]["drop"] == ["ALL"]


def test_ollama_has_its_own_bounds_and_the_api_keeps_its_own() -> None:
    deployment = patched_deployment()
    api, ollama = deployment["spec"]["template"]["spec"]["containers"]

    assert ollama["resources"] == {
        "requests": {"cpu": "1", "memory": "3Gi"},
        "limits": {"cpu": "4", "memory": "5Gi"},
    }
    assert api["resources"]["limits"] == {"cpu": "500m", "memory": "512Mi"}


def test_ollama_writes_only_to_its_own_empty_dirs() -> None:
    deployment = patched_deployment()
    volumes = {v["name"]: v for v in deployment["spec"]["template"]["spec"]["volumes"]}
    mounts = {m["mountPath"]: m["name"] for m in ollama_container()["volumeMounts"]}

    assert mounts == {"/home/ollama": "ollama-home", "/tmp": "ollama-tmp"}
    assert volumes["ollama-home"]["emptyDir"] == {"sizeLimit": "1Gi"}
    assert volumes["ollama-tmp"]["emptyDir"] == {"sizeLimit": "1Gi"}
    assert env(ollama_container())["HOME"] == "/home/ollama"


def test_base_manifests_stay_without_ollama() -> None:
    for path in BASE_DIR.glob("*.yaml"):
        assert "ollama" not in path.read_text(encoding="utf-8").lower(), path


def test_image_recipe_listens_on_loopback_and_runs_unprivileged() -> None:
    recipe = DOCKERFILE.read_text(encoding="utf-8")

    assert "FROM ollama/ollama:${OLLAMA_VERSION}" in recipe
    assert "OLLAMA_HOST=127.0.0.1:11434" in recipe
    assert "OLLAMA_MODELS=/models" in recipe
    assert "USER 10001:10001" in recipe


def test_build_script_checks_every_model_file() -> None:
    script = BUILD_SCRIPT.read_text(encoding="utf-8")

    assert "set -euo pipefail" in script
    assert "sha256sum" in script
    assert "sha256 mismatch" in script
    assert f'TAG="{IMAGE}"' in script

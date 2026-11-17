"""Static contract tests for optional local Kubernetes manifests."""

from __future__ import annotations

from pathlib import Path

BASE_DIR = Path("k8s/base")


def read_manifest(filename: str) -> str:
    """Return one manifest file as text."""
    path = BASE_DIR / filename
    assert path.is_file(), f"Expected Kubernetes manifest: {path}"
    return path.read_text(encoding="utf-8")


def test_kustomization_declares_all_required_resources() -> None:
    content = read_manifest("kustomization.yaml")

    assert "kind: Kustomization" in content
    assert "namespace: project5-ai" in content
    assert "  - namespace.yaml" in content
    assert "  - configmap.yaml" in content
    assert "  - deployment.yaml" in content
    assert "  - service.yaml" in content


def test_namespace_and_configmap_are_non_secret_runtime_contracts() -> None:
    namespace = read_manifest("namespace.yaml")
    configmap = read_manifest("configmap.yaml")

    assert "kind: Namespace" in namespace
    assert "name: project5-ai" in namespace

    assert "kind: ConfigMap" in configmap
    assert "name: project5-api-config" in configmap
    assert "PROJECT5_ENVIRONMENT: \"local\"" in configmap
    assert "PROJECT5_LOG_LEVEL: \"INFO\"" in configmap
    assert "PROJECT5_API_HOST" not in configmap
    assert "PROJECT5_API_PORT" not in configmap
    assert "kind: Secret" not in configmap
    assert "API_KEY" not in configmap


def test_deployment_uses_local_image_and_health_probes() -> None:
    deployment = read_manifest("deployment.yaml")

    assert "kind: Deployment" in deployment
    assert "name: project5-rag-api" in deployment
    assert "replicas: 1" in deployment
    assert "image: project5-rag-api:local" in deployment
    assert "imagePullPolicy: Never" in deployment
    assert "containerPort: 8005" in deployment
    assert "readinessProbe:" in deployment
    assert "livenessProbe:" in deployment
    assert deployment.count("path: /health") == 2
    assert "readOnlyRootFilesystem: true" in deployment
    assert "allowPrivilegeEscalation: false" in deployment
    assert "mountPath: /tmp" in deployment
    assert "emptyDir: {}" in deployment


def test_deployment_declares_local_resource_bounds() -> None:
    deployment = read_manifest("deployment.yaml")

    assert "requests:" in deployment
    assert "limits:" in deployment
    assert "cpu: 100m" in deployment
    assert "memory: 128Mi" in deployment
    assert "cpu: 500m" in deployment
    assert "memory: 512Mi" in deployment


def test_manifest_base_excludes_unsupported_runtime_components() -> None:
    content = "\n".join(
        read_manifest(filename)
        for filename in (
            "kustomization.yaml",
            "namespace.yaml",
            "configmap.yaml",
            "deployment.yaml",
            "service.yaml",
        )
    )

    forbidden_markers = (
        "kind: Secret",
        "kind: Ingress",
        "kind: HorizontalPodAutoscaler",
        "hostPath:",
        "data/generated",
        "vector_index",
        "airflow",
        "postgres",
    )

    for marker in forbidden_markers:
        assert marker not in content


def test_service_is_internal_clusterip_on_api_port() -> None:
    service = read_manifest("service.yaml")

    assert "kind: Service" in service
    assert "name: project5-rag-api" in service
    assert "type: ClusterIP" in service
    assert "port: 8005" in service
    assert "targetPort: http" in service

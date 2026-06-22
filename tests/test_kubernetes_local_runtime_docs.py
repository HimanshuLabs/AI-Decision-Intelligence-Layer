"""Truth-contract tests for local Kubernetes runtime documentation."""

from pathlib import Path

DOC_PATH = Path("docs/kubernetes_local_runtime.md")


def normalized_doc() -> str:
    return " ".join(DOC_PATH.read_text(encoding="utf-8").split())


def test_kubernetes_local_runtime_doc_states_scope() -> None:
    assert DOC_PATH.is_file()

    text = normalized_doc()
    required = (
        "kind-project5-local",
        "project5-ai",
        "project5-rag-api",
        "project5-rag-api:local",
        "imagePullPolicy: Never",
        "ClusterIP",
        "/health",
        "/metrics",
        "/index/status",
        "/retrieve",
        "/answer",
    )

    missing = tuple(item for item in required if item not in text)

    assert not missing, f"Missing local runtime scope claims: {missing}"


def test_kubernetes_local_runtime_doc_states_boundaries() -> None:
    text = normalized_doc()
    required = (
        "project5-vector-index-local",
        "/app/data/generated/vector_index",
        "not part of",
        "k8s/base",
        "not committed",
        "production artifact-distribution design",
        "ignored by Git",
        "deterministic test double",
        "not evidence of",
        "production-quality answer generation",
        "Cloud Kubernetes deployment",
        "Container image registry publishing",
        "Ingress, public networking, TLS, or DNS",
        "Horizontal Pod Autoscaling",
        "PersistentVolume-backed vector-index storage",
        "Production artifact-distribution or index-refresh workflow",
    )

    missing = tuple(item for item in required if item not in text)

    assert not missing, f"Missing local runtime boundary claims: {missing}"

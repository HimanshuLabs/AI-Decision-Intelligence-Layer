"""Truth-contract tests for the project README."""

from __future__ import annotations

from pathlib import Path

README_PATH = Path("README.md")
APP_PATH = Path("src/project5_ai/api/app.py")


def read_readme() -> str:
    """Return the repository README text."""
    return README_PATH.read_text(encoding="utf-8")


def test_readme_states_retrieval_first_local_first_boundary() -> None:
    readme = read_readme()

    normalized_readme = " ".join(readme.split())

    assert "This is a **Data Engineering platform layer**" in readme
    assert "Retrieval is the evidence layer." in normalized_readme
    assert "insufficient-evidence outcome" in readme
    assert "The default answer provider is `mock`." in readme
    assert "Ollama is optional and local-only." in readme


def test_readme_documents_implemented_api_routes() -> None:
    readme = read_readme()
    app_source = APP_PATH.read_text(encoding="utf-8")

    expected_routes = (
        ("GET /console", '@app.get("/console"'),
        ("GET /health", '@app.get("/health"'),
        ("GET /index/status", '@app.get("/index/status"'),
        ("GET /index/summary", '@app.get("/index/summary"'),
        ("GET /metrics", '@app.get("/metrics"'),
        ("POST /documents/search", '@app.post("/documents/search"'),
        ("POST /retrieve", '@app.post("/retrieve"'),
        ("POST /answer", '@app.post("/answer"'),
    )

    for documented_route, source_route in expected_routes:
        assert documented_route in readme
        assert source_route in app_source


def test_readme_states_current_local_only_boundaries() -> None:
    readme = read_readme()

    expected_boundaries = (
        "Cloud deployment",
        "Managed vector database",
        "Production Airflow deployment or executor configuration",
        "Production Kubernetes runtime",
        "Enterprise authentication, SSO, or RBAC",
        "SQL execution through the query router",
        "Live anomaly or metrics backend execution through the router",
        "External paid LLM APIs",
    )

    for boundary in expected_boundaries:
        assert boundary in readme


def test_readme_links_to_current_documentation_map() -> None:
    readme = read_readme()

    expected_docs = (
        "docs/architecture.md",
        "docs/data_sources.md",
        "docs/document_generation.md",
        "docs/embedding_and_indexing.md",
        "docs/retrieval_design.md",
        "docs/retrieval_api_operations.md",
        "docs/rag_evaluation.md",
        "docs/local_alerting.md",
        "docs/operations_runbook.md",
        "docs/airflow_local_runtime.md",
        "docs/docker_api_runtime.md",
        "docs/kubernetes_local_runtime.md",
        "docs/ci_cd_validation.md",
    )

    for document_path in expected_docs:
        assert document_path in readme
        assert Path(document_path).is_file()


def test_readme_documents_console_and_current_sample_corpus_boundary() -> None:
    readme = read_readme()

    required = (
        "## Decision Intelligence Console",
        "`GET /console`",
        "`GET /index/summary`",
        "two deterministic Real-time-personalization-pipeline",
        "`evt_sample_001` and `evt_sample_002`",
        "not comprehensive runtime ingestion from the upstream repositories",
        "runtime evidence is not currently indexed",
        "raw vectors",
        "prompt content",
    )

    for item in required:
        assert item in readme

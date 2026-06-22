# Project 5: AI Decision Intelligence Layer

A local-first Retrieval-Augmented Generation platform that turns validated data
artifacts into traceable retrieval evidence and grounded answers.

This is a **Data Engineering platform layer**, not a generic chatbot. Retrieval
is the evidence layer. The LLM, when enabled, is only the final reasoning layer
after retrieval.

## Purpose

Project 5 extends the earlier platform projects with a local Decision Intelligence
layer:

```text
Projects 1–4 source contracts and local extracts
        ↓
RAG document generation
        ↓
validation, hashing, chunking, and lineage metadata
        ↓
deterministic local embeddings
        ↓
local NumPy vector index and incremental indexing watermarks
        ↓
vector, keyword, and hybrid retrieval with metadata filters
        ↓
heuristic reranking and controlled query routing
        ↓
retrieval evidence API
        ↓
optional grounded answer generation
```

The platform fails safely when evidence is missing: it returns an explicit
insufficient-evidence outcome instead of inventing an answer.

## Project inputs

Project 5 is designed to consume governed data contracts from the earlier work:

| Source project | Intended role in Project 5 |
|---|---|
| Project 1 | Streaming events, feature-serving context, replay, and operational evidence |
| Project 2 | Batch lakehouse and marketing analytics context |
| Project 3 | Warehouse, marts, SCD2, and reporting context within the Project 2 platform |
| Project 4 | Model versions, anomaly outputs, drift checks, rollback, and ML operations context |

The current local pipeline is validated with deterministic local source extracts
and sample artifacts. It does not claim live ingestion from every upstream
system.

## Implemented locally

### RAG artifact pipeline

- Source extraction contracts and lineage metadata
- Deterministic document generation from structured source records
- Document validation and SHA-256 hash verification
- Deterministic word-overlap chunking
- Chunk-level lineage, metadata, and hash preservation
- Deterministic local hash embeddings for repeatable tests
- Local NumPy vector index
- Incremental indexing with document state and high-watermarks
- Local pipeline runner, pipeline status inspection, and operator smoke scripts

### Retrieval and answer layer

- Dense vector retrieval
- Local BM25-style keyword retrieval
- Hybrid keyword/vector retrieval using reciprocal-rank fusion
- Metadata filtering by source, entity, domain, timestamps, schema version, and
  security-classification placeholder
- Deterministic heuristic reranking
- Controlled query router with safe, non-executing SQL, anomaly, metrics, and
  vector-tool boundaries
- `POST /documents/search` for evidence search
- `POST /retrieve` for no-LLM evidence retrieval
- `POST /answer` for retrieval-first grounded answers
- Mock LLM provider as the default for tests and local validation
- Optional local Ollama provider for `/answer`
- Deterministic grounded-answer validation
- Structured answer audit logging without answer text, evidence text, prompt
  text, or full response payloads

### Evaluation and observability

- Deterministic RAG evaluation dataset
- Precision@K, recall@K, MRR, citation coverage, unsupported-answer rate, and
  insufficient-evidence correctness metrics
- Prometheus metrics exposed through `GET /metrics`
- Local Prometheus scrape configuration
- Local Grafana datasource and dashboard provisioning
- Deterministic local alert events, rules, evaluation, and JSONL output
- Local operations runbook and alert evaluation script

### Local orchestration and delivery

- Local RAG pipeline runner
- Isolated local Airflow runtime in `.venv-airflow`
- Airflow DAG for the local RAG artifact pipeline
- Validated local Airflow CLI and UI DAG runs on `127.0.0.1:8085`
- API-only Docker runtime on `127.0.0.1:8005`
- GitHub Actions validation workflow with repository guards, application tests,
  Docker build validation, and Airflow DAG parse validation

## API surface

| Route | Purpose |
|---|---|
| `GET /health` | API health status |
| `GET /index/status` | Local vector-index status |
| `GET /metrics` | Prometheus text metrics |
| `POST /documents/search` | Evidence search |
| `POST /retrieve` | No-LLM retrieval evidence and citations |
| `POST /answer` | Retrieval-first grounded answer generation |

`/retrieve` never generates an answer. `/answer` retrieves evidence first, then
uses the selected provider only after evidence is available.

## Local quick start

Activate the Project 5 application environment:

```bash
cd "$HOME/Desktop/Project-5-AI-Decision-Intelligence-Layer"
source .venv/bin/activate
```

Run the deterministic local pipeline:

```bash
python scripts/run_local_pipeline.py \
  --repo-root . \
  --mode sample \
  --pretty
```

Inspect local artifacts and index state:

```bash
python scripts/check_pipeline_status.py \
  --repo-root . \
  --pretty
```

Start the API:

```bash
python -m uvicorn project5_ai.api.app:app \
  --host 127.0.0.1 \
  --port 8005
```

Open the local API documentation:

```text
http://127.0.0.1:8005/docs
```

Run the full local validation suite:

```bash
python -m pytest -q
python -m ruff check .
```

## Optional local Ollama

The default answer provider is `mock`. It requires no model server, API key, or
paid service.

Ollama is optional and local-only. It is not required for tests, CI, Docker
smoke checks, local pipeline execution, Prometheus, Grafana, or Airflow.

See `docs/retrieval_api_operations.md` for the validated Ollama request shape
and runtime prerequisites.

## Local runtime ports

| Service | Address |
|---|---|
| FastAPI / RAG API | `127.0.0.1:8005` |
| Prometheus | `127.0.0.1:9095` |
| Grafana | `127.0.0.1:3005` |
| Project 5 Airflow UI | `127.0.0.1:8085` |

Project 5 does not use Project 1's Airflow port `8080`.

## Documentation map

| Document | Scope |
|---|---|
| `docs/architecture.md` | Local architecture, flows, lineage, and boundaries |
| `docs/data_sources.md` | Source contracts and Projects 1–4 roles |
| `docs/document_generation.md` | Document generation, validation, hashing, and metadata |
| `docs/embedding_and_indexing.md` | Deterministic embeddings, vector indexing, and watermarks |
| `docs/retrieval_design.md` | Retrieval, filtering, hybrid search, routing, reranking, and observability |
| `docs/retrieval_api_operations.md` | API contracts, answers, metrics, validation, and audit logs |
| `docs/rag_evaluation.md` | Evaluation dataset, metrics, and limitations |
| `docs/local_alerting.md` | Local alert rules, events, and evaluation |
| `docs/operations_runbook.md` | Pipeline, API, alerting, and operator workflows |
| `docs/airflow_local_runtime.md` | Isolated local Airflow runtime, DAG, and UI validation |
| `docs/docker_api_runtime.md` | Local API Docker runtime |
| `docs/kubernetes_local_runtime.md` | Optional local kind Kubernetes runtime and validation boundaries |
| `docs/ci_cd_validation.md` | GitHub Actions validation workflow |

## Explicit boundaries

Implemented locally does **not** mean production deployment.

Not implemented:

- Cloud deployment
- Managed vector database
- Production Airflow deployment or executor configuration
- Production Kubernetes runtime
- Enterprise authentication, SSO, or RBAC
- SQL execution through the query router
- Live anomaly or metrics backend execution through the router
- PostgreSQL persistence for answer audit events
- Prometheus alert rules, Alertmanager, or external alert delivery
- External paid LLM APIs

Planned work must remain optional, config-driven, and independently validated.
No paid API, cloud service, or Ollama runtime is required for the default test
and CI path.

# AI-Decision-Intelligence-Layer Architecture

## Scope

This repository is a local-first AI Decision Intelligence Layer built over the data
platform work in the upstream repositories (Real-time-personalization-pipeline, Batch-Lakehouse-Marketing-Analytics and ML-Pipeline-Anomaly-Detection).

It is not a generic chatbot. Retrieval is the evidence layer. Optional LLM
generation happens only after retrieval returns usable evidence.

## Architecture principles

- Retrieval occurs before generation.
- Evidence must remain traceable to source records and chunk metadata.
- No relevant evidence produces an explicit insufficient-evidence outcome.
- Default tests and CI use deterministic local components.
- Optional local Ollama generation is never required for the default path.
- Local implementation is not a claim of cloud or production deployment.

## Platform inputs

| Source project | Role in AI-Decision-Intelligence-Layer |
|---|---|
| Real-time-personalization-pipeline | Streaming events, feature-serving context, replay, and operational evidence |
| Batch-Lakehouse-Marketing-Analytics | Batch lakehouse and marketing analytics context |
| Batch-Lakehouse-Marketing-Analytics, warehouse layer | Warehouse, marts, SCD2, and reporting context within the lakehouse |
| ML-Pipeline-Anomaly-Detection | Model versions, anomaly outputs, drift checks, rollback, and ML operations context |

The current pipeline uses deterministic local source extracts and sample
artifacts. It does not claim live ingestion from every upstream source.

## Artifact pipeline

```text
source extract records
        ↓
deterministic RAG document generation
        ↓
document validation and hash verification
        ↓
word-overlap chunking with lineage metadata
        ↓
deterministic local embeddings
        ↓
local NumPy vector index
        ↓
incremental indexing with watermarks
```

Documents and chunks preserve source project, source system, source entity,
source record ID, timestamps, schema version, document hashes, pipeline run IDs,
domain tags, and embedding metadata.

## Retrieval and answer flow

```text
client request
        ↓
FastAPI retrieval API
        ↓
metadata filters, retrieval mode, and optional reranking
        ↓
vector / keyword / hybrid retrieval
        ↓
retrieved evidence, scores, citations, and trace metadata
        ↓
POST /retrieve returns evidence only
        ↓
POST /answer optionally invokes mock or local Ollama generation
        ↓
grounded-answer validation and structured audit logging
```

Implemented retrieval modes are dense vector search, local keyword search, and
hybrid reciprocal-rank fusion. Metadata filters support source, entity, domain,
timestamps, schema version, and a security-classification placeholder.

The controlled query router can classify vector, SQL, anomaly, and metrics
queries. SQL execution, live anomaly lookup, and live metrics lookup through
that router are not implemented.

## Local observability and evaluation

```text
FastAPI metrics
        ↓
Prometheus scrape target
        ↓
local Grafana dashboard

local observations
        ↓
deterministic alert rules
        ↓
JSONL or in-memory alert events
```

The API exposes Prometheus text metrics at `GET /metrics`. Local Prometheus and
Grafana configuration are implemented for operator visibility.

RAG evaluation is deterministic and local. It measures retrieval quality and
grounded-answer behavior through precision@K, recall@K, MRR, citation coverage,
unsupported-answer rate, and insufficient-evidence correctness.

Local alert evaluation does not scrape Prometheus, use Alertmanager, persist to
PostgreSQL, or send Slack, email, or webhook notifications.

## Local orchestration and delivery

The local pipeline runner executes the artifact stages. An isolated Airflow
runtime in `.venv-airflow` provides a local DAG and UI validation path on
`127.0.0.1:8085`.

The API can run locally or through the API-only Docker runtime on
`127.0.0.1:8005`. Docker does not containerize Airflow, PostgreSQL, Ollama,
Prometheus, or Grafana in the API compose file.

GitHub Actions validates repository hygiene, Python tests, Ruff, Docker image
builds, and Airflow DAG parsing. CI does not require Ollama, paid APIs, live
Prometheus, live Grafana, or an Airflow webserver.

## Explicit boundaries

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

Future components must remain optional, config-driven, and independently
validated.

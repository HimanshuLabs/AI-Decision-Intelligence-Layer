# AI-Decision-Intelligence-Layer

A local-first Retrieval-Augmented Generation platform that converts validated data
artifacts into traceable retrieval evidence and, when explicitly requested,
grounded answers.

This is a **Data Engineering platform layer**, not a generic chatbot.

Retrieval is the evidence layer. The LLM, when enabled, is only the final reasoning layer after retrieval.

## Scale run

On 2026-12-01 the index was rebuilt from empty against the scaled platform.
[Batch-Lakehouse-Marketing-Analytics] built a synthetic shop of about 4 lakh
(400,000) customers, which [Real-time-personalization-pipeline] and
[ML-Pipeline-Anomaly-Detection] use. The index read bounded slices of all three:

* the anomaly-detection pipeline, with model v008 in production: all 8 registry
  records, 2,000 of the 59,255 anomalies of its latest batch run (a fixed slice,
  reported as truncated) and all 349 drift rows;
* the personalization pipeline: the first 1,000 of its 3,83,965 active users,
  reported as truncated;
* the lakehouse: 1,435 records of its reporting marts, read-only (see
  [`docs/data_sources.md`](docs/data_sources.md), "Reading the marts");
* the two committed sample events.

That is 4,794 documents. On this index the labelled tuning questions gave
on-topic 56 of 57 (mean reciprocal rank 0.9868), off-topic 43 of 43 refused and
question injection 6 of 6 refused; the holdout gave on-topic 24 of 24 and
off-topic 23 of 24 refused. The results are in
[`docs/rag_evaluation.md`](docs/rag_evaluation.md), "Results with the search and
answer rules of 2026-12-01".

The index of 2026-11-30 held the same anomaly-detection, personalization and
sample documents, 3,359 in all. 46 index checks passed on that build, after a
repeat run and on the live copy; the same checks passed on the rebuilds from
empty of 2026-11-27 and 2026-11-28. The evidence, as check names, counts and
hashes, is in [`docs/scale_run_evidence.md`](docs/scale_run_evidence.md).

Scope: synthetic data, one local machine (16 threads), not production. CI builds
and tests the code on the two-record sample index (2663 tests); it does not
prove the scale. The scale evidence is this one local run.

### Running at scale

Both upstream services must be running for the read. Build the new index in a
new directory and swap it in as
[`docs/operations_runbook.md`](docs/operations_runbook.md) describes, in its
sections "ML-Pipeline-Anomaly-Detection pipeline run", "Real-time-personalization-pipeline run" and "Rebuilding the
index after a source was replaced".

## Purpose

This repository extends the upstream repositories with a local Decision Intelligence Layer that
keeps evidence, lineage, validation, and operational boundaries visible.

```text
Upstream source contracts and local extracts
        ↓
document generation, validation, hashing, and chunking
        ↓
deterministic embeddings and local vector indexing
        ↓
metadata-filtered vector, keyword, and hybrid retrieval
        ↓
heuristic reranking and controlled query routing
        ↓
retrieval evidence API
        ↓
optional grounded answer generation
```

When usable evidence is absent, the platform returns an explicit
insufficient-evidence outcome rather than inventing an answer.

## Relationship to the upstream repositories

| Source project | Role represented in AI-Decision-Intelligence-Layer                                               |
| -------------- | --------------------------------------------------------------------------- |
| Real-time-personalization-pipeline      | Streaming-event, feature-serving, replay, and operational context           |
| Batch-Lakehouse-Marketing-Analytics      | Batch lakehouse and marketing analytics context                             |
| Batch-Lakehouse-Marketing-Analytics, warehouse layer | Warehouse, marts, SCD2, and reporting context within the lakehouse |
| ML-Pipeline-Anomaly-Detection      | Model-version, anomaly, drift, rollback, and ML operations context          |

The sample corpus, built with `--mode sample` and used by CI and the tests,
contains two deterministic Real-time-personalization-pipeline streaming-event chunks for
`evt_sample_001` and `evt_sample_002`. It is a small local proof corpus,
not comprehensive runtime ingestion from the upstream repositories.
The local index built on 2026-12-01 also holds bounded reads of
[ML-Pipeline-Anomaly-Detection], [Real-time-personalization-pipeline] and the
reporting marts of [Batch-Lakehouse-Marketing-Analytics]: 4,794 documents in all
(see `docs/data_sources.md`). Of [Batch-Lakehouse-Marketing-Analytics], the
warehouse schema, files, dbt and Power BI runtime evidence is not currently indexed.

## Implemented locally

### Artifact and lineage pipeline

* Source contracts, source availability probing, and lineage metadata
* Deterministic document generation from structured source records
* Document validation and SHA-256 hash verification
* Deterministic word-overlap chunking with chunk-level lineage
* Deterministic local hash embeddings for repeatable tests
* Local NumPy vector index and incremental indexing watermarks
* Local pipeline runner, status inspection, evaluation, and alert scripts

### Retrieval and grounded answers

* Dense vector retrieval, local keyword retrieval, and hybrid reciprocal-rank fusion
* Metadata filters for source, entity, domain, timestamps, schema version, and
  security-classification placeholder
* Deterministic heuristic reranking
* Controlled router with non-executing SQL, anomaly, metrics, and vector-tool
  boundaries
* Evidence-only search and retrieval endpoints
* Retrieval-first grounded answer endpoint
* Deterministic grounding validation and structured answer audit events

The default answer provider is `mock`. It is deterministic and safe for tests,
CI, Docker validation, and local API smoke checks.

Ollama is optional and local-only. It is not required for the default runtime,
tests, CI, Docker validation, Prometheus, Grafana, or Airflow.

### Observability and operations

* Prometheus text metrics through `GET /metrics`
* Local Prometheus scrape configuration
* Provisioned local Grafana datasource and dashboard
* Deterministic local alert rules, alert evaluation, and JSONL alert events
* Local Airflow runtime and RAG artifact DAG
* API-only Docker runtime with read-only vector-index and watermark-state mounts
* Local kind Kubernetes validation path
* GitHub Actions repository guard, tests, Ruff, Docker build, and Airflow DAG parse

## Retrieval-first rule

`POST /retrieve` is evidence-only. It never generates an answer or calls an LLM.

`POST /answer` retrieves evidence first. It invokes the selected provider only
after retrieval returns usable evidence. If retrieval is empty, or no result
clears the server-side relevance floor, the provider is not used.

## Local runtime stack

| Component            | Address or state                                        |
| -------------------- | ------------------------------------------------------- |
| FastAPI / RAG API    | `127.0.0.1:8005`                                        |
| Prometheus           | `127.0.0.1:9095`                                        |
| Grafana              | `127.0.0.1:3005`                                        |
| AI-Decision-Intelligence-Layer Airflow UI | `127.0.0.1:8085`                                        |
| AI-Decision-Intelligence-Layer PostgreSQL | `5436` reserved; not provisioned by the default runtime |

This repository does not use the feature pipeline's Airflow port `8080`.

## Quick start

Activate the AI-Decision-Intelligence-Layer application environment:

```bash
cd AI-Decision-Intelligence-Layer
source .venv/bin/activate
```

Run the deterministic local artifact pipeline:

```bash
python scripts/run_local_pipeline.py \
  --repo-root . \
  --mode sample \
  --pretty
```

Inspect generated artifacts, index state, and watermark state:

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

In another terminal, run the API smoke check:

```bash
source .venv/bin/activate

python scripts/smoke_api.py \
  --base-url http://127.0.0.1:8005 \
  --pretty
```

Open local API documentation:

```text
http://127.0.0.1:8005/docs
```

## API surface

| Route                    | Purpose                                    |
| ------------------------ | ------------------------------------------ |
| `GET /console`           | Evidence-first local operator console      |
| `GET /health`            | API process and local runtime identity     |
| `GET /ready`             | Whether the index can answer a search (200 or 503) |
| `GET /index/status`      | Local vector-index presence and metadata   |
| `GET /index/summary`     | Safe index, embedding, and freshness view  |
| `GET /metrics`           | Prometheus text metrics                    |
| `POST /documents/search` | Retrieved evidence-chunk search            |
| `POST /retrieve`         | No-LLM retrieval evidence and citations    |
| `POST /answer`           | Retrieval-first grounded answer generation |

Detailed request bodies, response shapes, failure behavior, mock-provider use,
and optional Ollama prerequisites are documented in
[`docs/retrieval_api_operations.md`](docs/retrieval_api_operations.md).

## Decision Intelligence Console

`GET /console` serves the local evidence-first operator console from the
existing FastAPI process. It is not a separate frontend service or chatbot.

"Ask" sends one `POST /answer` request, which searches first on the server and
then answers from the records it kept. "Show evidence only" searches through
`POST /retrieve`; the grounded-answer control then asks for an answer to the
same question with the same settings.

The console renders retrieved evidence, citations, reranking details, source
lineage, provider status, and insufficient-evidence behavior. It uses
`GET /index/summary` for safe aggregate index, embedding, and watermark
metadata.

Its "Source reads" block shows, for each source, the records read, the slice
limit and whether the read was truncated; for an index built before reads were
recorded it says that the reads are not known, and it never guesses.
The page and the mock answer name each source by its repository name, such as
ML-Pipeline-Anomaly-Detection; the index, the API contracts and every stored
`source_project` value keep the stored form.
The source repository filter is a dropdown (Any,
Real-time-personalization-pipeline, Batch-Lakehouse-Marketing-Analytics or
ML-Pipeline-Anomaly-Detection) that sends
the stored value. `/console/assets/` serves only `console.css` and
`console.js`; the page itself is served at `GET /console` only.

`GET /index/summary` intentionally excludes local filesystem paths, source
input paths, raw vectors, raw index files, prompt content, and full generated
artifact payloads.

## Local runtime validation

The repository includes validated local runtime paths:

* Airflow DAG execution and UI validation on `127.0.0.1:8085`
* API Docker runtime on `127.0.0.1:8005`
* Local kind Kubernetes API validation with a transient local index overlay
* Prometheus and Grafana operator visibility
* GitHub Actions validation for repository hygiene, application tests, Ruff,
  Docker builds, and Airflow DAG parsing

The final local validation record and its explicit limitations are documented in
[`docs/final_validation.md`](docs/final_validation.md).

## Documentation map

### Architecture and data contracts

* [`docs/architecture.md`](docs/architecture.md) — architecture, lineage, and boundaries
* [`docs/data_sources.md`](docs/data_sources.md) — source contracts and the roles of the upstream repositories
* [`docs/document_generation.md`](docs/document_generation.md) — document generation, validation, hashing, and metadata
* [`docs/embedding_and_indexing.md`](docs/embedding_and_indexing.md) — embeddings, local vector indexing, and watermarks

### Retrieval, answers, and evaluation

* [`docs/retrieval_design.md`](docs/retrieval_design.md) — retrieval, metadata filters, hybrid search, routing, reranking, and observability
* [`docs/retrieval_api_operations.md`](docs/retrieval_api_operations.md) — API contracts, grounding, metrics, and answer audit logging
* [`docs/rag_evaluation.md`](docs/rag_evaluation.md) — deterministic evaluation dataset, metrics, and limits

### Operations and local runtimes

* [`docs/operations_runbook.md`](docs/operations_runbook.md) — pipeline, API, evaluation, and operator commands
* [`docs/local_alerting.md`](docs/local_alerting.md) — local alert rules, events, and evaluation
* [`docs/airflow_local_runtime.md`](docs/airflow_local_runtime.md) — isolated Airflow runtime, DAG, and UI validation
* [`docs/docker_api_runtime.md`](docs/docker_api_runtime.md) — API-only Docker runtime
* [`docs/kubernetes_local_runtime.md`](docs/kubernetes_local_runtime.md) — optional local kind validation path
* [`docs/ci_cd_validation.md`](docs/ci_cd_validation.md) — GitHub Actions validation workflow
* [`docs/final_validation.md`](docs/final_validation.md) — recorded final local validation evidence
* [`docs/scale_run_evidence.md`](docs/scale_run_evidence.md) — the scale run of 2026-11-27 and the index of 2026-11-30: reads, index checks, hashes and evaluation totals

## Current boundaries

Implemented local behavior is not a production deployment claim.

This repository does not implement:

* Cloud deployment
* Managed vector database
* Production Airflow deployment or executor configuration
* Production Kubernetes runtime
* Enterprise authentication, SSO, or RBAC
* SQL execution through the query router
* Live anomaly or metrics backend execution through the router
* PostgreSQL persistence for answer audit events
* Prometheus alert rules, Alertmanager, or external alert delivery
* External paid LLM APIs

The validated local corpus is intentionally small and deterministic. It proves
pipeline, retrieval, grounding, and operator-control behavior; it does not
prove comprehensive live ingestion, production scale, production SLA, or
production resilience.

[ML-Pipeline-Anomaly-Detection]: https://github.com/HimanshuLabs/ML-Pipeline-Anomaly-Detection
[Real-time-personalization-pipeline]: https://github.com/HimanshuLabs/Real-time-personalization-pipeline
[Batch-Lakehouse-Marketing-Analytics]: https://github.com/HimanshuLabs/Batch-Lakehouse-Marketing-Analytics

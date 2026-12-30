# Final Local Validation Report

## Validation status

**Status: local validation passed. This is not production sign-off.**

This report records the final validation evidence collected on June 24,
2026 for AI-Decision-Intelligence-Layer.

The report baseline was commit `19ff97a` before this documentation change.
At that point, the local branch was ahead of `origin/main` by three commits.

## Scope

Validated locally on a developer machine:

- deterministic document, chunking, embedding, indexing, retrieval, and
  evaluation paths;
- FastAPI retrieval and grounded-answer endpoints;
- local Airflow orchestration;
- local Docker API runtime;
- local kind Kubernetes runtime;
- Prometheus text metrics emitted by the API;
- repository test, lint, generated-file, local-runtime, and secret guards.

Not validated:

- cloud deployment;
- managed Kubernetes, managed Airflow, or managed vector databases;
- production authentication, authorization, RBAC, or network policy;
- paid LLM providers;
- production load, resilience, disaster recovery, or security testing.

## Automated repository validation

The automated final-validation runner passed after commit `19ff97a`.

| Check | Result |
|---|---|
| Full pytest suite | Passed; run the validation commands in this report for the current result. |
| Ruff | `All checks passed!` |
| Git worktree before and after validation | clean |
| Tracked generated/cache/runtime/secret guard | passed |
| Required validation asset check | 20 assets present |

The runner writes its JSON result beneath `data/generated/final_validation/`.
Generated validation output remains ignored by Git.

## Local retrieval corpus and pipeline state

The validated local corpus contains two deterministic Real-time-personalization-pipeline streaming-event
chunks. The local NumPy vector index reports:

- collection: `project5_local`;
- embedding dimension: `64`;
- index version: `local-index-v001`;
- indexed document count: `2`;
- required pipeline artifacts: `7`;
- failed required artifacts: `0`.

This validates the local retrieval mechanics and lineage fields. It does not
prove comprehensive ingestion of the upstream repositories (Real-time-personalization-pipeline, Batch-Lakehouse-Marketing-Analytics and ML-Pipeline-Anomaly-Detection).

## Retrieval API and grounded answer validation

The local API was started on `127.0.0.1:8005` and shut down cleanly after
validation.

Validated endpoint behavior:

| Endpoint | Result |
|---|---|
| `GET /health` | `200` |
| `GET /metrics` | Prometheus text exposition |
| `POST /retrieve` | `200`, two Real-time-personalization-pipeline evidence chunks |
| `POST /answer` | `200`, retrieval-first mock answer with two citations |
| OpenAPI contract | `/health`, `/metrics`, `/retrieve`, and `/answer` present |

During the runtime smoke test, the retrieval request counter, answer request
counter, and selected-LLM-provider counter all increased.

The answer validation used `llm_provider=mock`. The mock provider proves
retrieval-first control flow, evidence propagation, citation handling, and
grounding checks. It is deterministic test plumbing, not a claim of
human-quality answer synthesis.

Dedicated answer-audit tests passed. Audit events were not visible in Uvicorn
stdout during the smoke test, so audit-event behavior is supported by the
repository tests rather than by stdout observation.

## Airflow orchestration validation

The isolated Airflow environment reported version `3.2.2`.

Validated locally:

- 12 Airflow and DAG tests passed;
- DAG import check reported no broken DAG;
- `project5_local_rag_pipeline` was registered;
- `airflow dags test` completed successfully;
- evaluation, alert, and pipeline-status tasks completed successfully;
- the local pipeline dry run reported every stage as planned.

The Airflow UI was not relaunched during final validation. Prior local UI
validation is documented for `127.0.0.1:8085`.

The DAG test used logical date `2030-01-02` while executing in June 2026.
The resulting negative run-duration log is a synthetic test-date artifact,
not a runtime performance metric.

## Local evaluation evidence

The Airflow DAG test ran the deterministic RAG evaluation dataset with three
cases:

- two Real-time-personalization-pipeline evidence-retrieval cases;
- one ML-Pipeline-Anomaly-Detection insufficient-evidence case.

Recorded local metrics:

| Metric | Value |
|---|---:|
| Average precision at K | `0.1333` |
| Average recall at K | `1.0` |
| Mean reciprocal rank | `0.6667` |
| Average retrieval latency | `152.986 ms` |

These results come from a two-document local sample corpus. They are
regression-validation evidence, not a production retrieval-quality benchmark.

## Docker runtime validation

The local Docker API runtime passed:

- 16 Docker-focused tests passed;
- Docker Compose configuration rendered;
- image `project5-rag-api:local` built successfully;
- container startup and health readiness passed;
- container `/metrics`, `/retrieve`, and mock `/answer` passed;
- container logs showed no traceback;
- Compose cleanup removed the temporary container and network;
- host port `8005` was released after cleanup.

## Local Kubernetes runtime validation

The local kind cluster is `project5-local`. The Kubernetes namespace is
`project5-ai`.

Validated locally:

- 8 Kubernetes-focused tests passed;
- Kustomize manifest render passed;
- Kubernetes server-side dry run passed;
- manifest apply passed;
- deployment `project5-rag-api` rolled out successfully;
- service `project5-rag-api` exposed port `8005`;
- temporary port-forward health, retrieval, and mock-answer smoke tests passed;
- deployment logs showed no traceback;
- temporary port-forward was stopped;
- Kubernetes resources were intentionally preserved after validation.

The validation script initially queried the kind cluster name as though it were
the Kubernetes namespace. That validation-script defect was corrected during
the session; the repository manifests were valid throughout.

### Historical pod restart evidence

The ready AI-Decision-Intelligence-Layer pod reported five historical restarts. The current
container was running and ready during final validation.

Retained evidence showed:

- previous termination reason: `Unknown`;
- previous termination exit code: `255`;
- no pod-specific events retained;
- previous-container logs contained health-check responses and no traceback.

The restart root cause could not be determined from retained local Kubernetes
evidence. Therefore, this project does not claim validated Kubernetes
resilience, failure recovery, or production stability.

## Current local boundaries

- The local runtime corpus contains only two Real-time-personalization-pipeline sample chunks.
- Batch-Lakehouse-Marketing-Analytics (with its warehouse layer) and ML-Pipeline-Anomaly-Detection runtime ingestion is not demonstrated
  by the validated local index.
- The mock provider is not a production LLM-quality evaluation.
- Optional Ollama runtime was not revalidated in this final pass.
- Prometheus API metrics were validated, but Prometheus and Grafana UI sessions
  were not relaunched in this final pass.
- Local kind Kubernetes validation is not cloud Kubernetes validation.
- No production security, authentication, authorization, or load testing claim
  is made.

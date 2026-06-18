# Retrieval API Operations

This document describes the currently implemented local retrieval API for Project 5.

Project 5 is a local-first AI Decision Intelligence Layer. The retrieval API is not a chatbot endpoint. It is an evidence retrieval boundary over generated Project 1-4 context. Retrieval remains the source of truth. LLM answer generation is not implemented in this checkpoint.

## Implemented status

Implemented locally:

- FastAPI application shell.
- `GET /health`.
- `GET /index/status`.
- `POST /documents/search`.
- `POST /retrieve`.
- Request and trace ID propagation with `X-Request-ID` and `X-Trace-ID`.
- Local vector index visibility from `data/generated/vector_index`.
- Document search over the local generated vector index.
- Metadata filtering for API-supported filter fields.
- Hybrid retrieval through the existing local search path.
- Deterministic heuristic reranking when `rerank=true`.
- Retrieved evidence with text, score, metadata, citation, rerank score, and rerank explanation.
- No-LLM evidence retrieval through `/retrieve`.
- Minimum score filtering for `/retrieve`.
- Empty result behavior when no matching or sufficient evidence is found.
- HTTP 503 mapping when local search execution fails.
- OpenAPI schema exposure.

Not implemented yet:

- Natural-language answer formatter.
- LLM answer generation.
- Prompt templates.
- PostgreSQL query/result logging.
- Prometheus metrics endpoint.
- Authentication or authorization.
- Direct in-process retrieval service replacing the local CLI adapter.
- Cloud vector database integration.
- OpenAI, Anthropic, Hugging Face, Pine Face, Pinecone, Milvus Cloud, AWS, GCP, or Databricks runtime dependency.

## Local runtime

Run from the repository root:

```bash
source .venv/bin/activate

python -m uvicorn project5_ai.api.app:app \
  --host 127.0.0.1 \
  --port 8005 \
  --log-level info
```

Project 5 reserves port `8005` for the local FastAPI retrieval API. Do not reuse Project 1 or Project 4 API ports for this service.

Runtime assumptions:

- The API runs locally on `127.0.0.1:8005`.
- Runtime index artifacts live under `data/generated/vector_index/`.
- Generated artifacts remain ignored by Git.
- Tests must not require external APIs or paid services.

Current local index files:

```text
data/generated/vector_index/vectors.npy
data/generated/vector_index/documents.jsonl
data/generated/vector_index/manifest.json
```

## Endpoints

### `GET /health`

Purpose:

- Confirms the API process is up.
- Confirms the service identity and local API port.

Example:

```bash
curl -s http://127.0.0.1:8005/health | python -m json.tool
```

Expected shape:

```json
{
  "service": "project5-retrieval-api",
  "status": "ok",
  "version": "0.1.0",
  "environment": "local",
  "api_port": 8005
}
```

This endpoint does not validate index freshness or retrieval readiness.

### `GET /index/status`

Purpose:

- Reports whether the local vector index snapshot is present.
- Counts records in `documents.jsonl`.
- Shows embedding model metadata from the first available document record.

Example:

```bash
curl -s http://127.0.0.1:8005/index/status | python -m json.tool
```

Expected local shape after the current sample index exists:

```json
{
  "status": "ok",
  "index_name": "project5_local",
  "backend": "numpy_local",
  "index_path": "data/generated/vector_index",
  "document_count": 2,
  "embedding_model": "deterministic-hash-embedding",
  "embedding_model_version": "local-v001",
  "last_updated_at": null
}
```

If the index directory or `documents.jsonl` is missing, the endpoint returns `status="empty"` and `document_count=0`.

This endpoint does not load vectors and does not perform search.

### `POST /documents/search`

Purpose:

- Searches the local generated vector index for evidence chunks.
- Returns retrieved documents only.
- Does not generate answers.
- Does not call an LLM.

Example request:

```bash
curl -s -X POST http://127.0.0.1:8005/documents/search \
  -H 'Content-Type: application/json' \
  -H 'X-Request-ID: req_manual_001' \
  -H 'X-Trace-ID: trace_manual_001' \
  -d '{
    "query": "show Project 1 streaming events",
    "top_k": 5,
    "mode": "hybrid",
    "rerank": true,
    "debug": true,
    "filters": {
      "source_project": "project1"
    }
  }' | python -m json.tool
```

Expected behavior with the current local sample index:

- HTTP 200.
- `status="ok"`.
- `total_results=2`.
- Each result includes document text.
- Each result includes metadata.
- Each result includes a citation.
- Each result includes rerank details when reranking is enabled.
- `debug_trace.details.implementation="local_cli_adapter"` when `debug=true`.

Unmatched filter example:

```bash
curl -s -X POST http://127.0.0.1:8005/documents/search \
  -H 'Content-Type: application/json' \
  -H 'X-Request-ID: req_manual_empty_001' \
  -H 'X-Trace-ID: trace_manual_empty_001' \
  -d '{
    "query": "show Project 4 anomalies",
    "top_k": 5,
    "mode": "hybrid",
    "rerank": true,
    "debug": true,
    "filters": {
      "source_project": "project4"
    }
  }' | python -m json.tool
```

Expected behavior with the current local sample index:

- HTTP 200.
- `status="empty"`.
- `total_results=0`.
- `results=[]`.
- `debug_trace.details.result_count=0`.

This is correct behavior when retrieval finds no usable evidence. A future answer layer must treat this as insufficient evidence.

### `POST /retrieve`

Purpose:

- Returns retrieval evidence for an answer-adjacent workflow.
- Does not generate natural-language answer text.
- Does not call an LLM.
- Reuses the local search service.
- Applies `min_score` after retrieval when provided.
- Returns `status="empty"` when no evidence remains after filtering.

Example request:

```bash
curl -s -X POST http://127.0.0.1:8005/retrieve \
  -H 'Content-Type: application/json' \
  -H 'X-Request-ID: req_retrieve_manual_001' \
  -H 'X-Trace-ID: trace_retrieve_manual_001' \
  -d '{
    "query": "show Project 1 streaming events",
    "top_k": 5,
    "mode": "hybrid",
    "rerank": true,
    "debug": true,
    "min_score": 0.1,
    "filters": {
      "source_project": "project1"
    }
  }' | python -m json.tool
```

Expected behavior with the current local sample index:

- HTTP 200.
- `status="ok"`.
- `total_results=2`.
- Response contains evidence records only.
- Response does not contain an `answer` field.
- Each evidence record includes text, score, metadata, citation, rerank score, and rerank explanation.
- `debug_trace.details.implementation="local_cli_adapter"`.
- `debug_trace.details.min_score=0.1`.
- `debug_trace.details.pre_min_score_result_count=2`.
- `debug_trace.details.post_min_score_result_count=2`.

High `min_score` example:

```bash
curl -s -X POST http://127.0.0.1:8005/retrieve \
  -H 'Content-Type: application/json' \
  -H 'X-Request-ID: req_retrieve_empty_manual_001' \
  -H 'X-Trace-ID: trace_retrieve_empty_manual_001' \
  -d '{
    "query": "show Project 1 streaming events",
    "top_k": 5,
    "mode": "hybrid",
    "rerank": true,
    "debug": true,
    "min_score": 0.5,
    "filters": {
      "source_project": "project1"
    }
  }' | python -m json.tool
```

Expected behavior with the current local sample index:

- HTTP 200.
- `status="empty"`.
- `total_results=0`.
- `results=[]`.
- Response does not contain an `answer` field.
- `debug_trace.details.result_count=2`.
- `debug_trace.details.pre_min_score_result_count=2`.
- `debug_trace.details.post_min_score_result_count=0`.

This is insufficient-evidence behavior. It is not an exception.

## Request fields

`POST /documents/search` and `POST /retrieve` accept:

| Field | Meaning |
| --- | --- |
| `query` | Natural-language retrieval query. Must be non-empty after trimming. |
| `top_k` | Maximum number of results. Valid range is enforced by API schema. |
| `mode` | Search mode. Current local search path supports vector, keyword, and hybrid modes. |
| `filters` | Metadata filters mapped to the local search CLI. |
| `rerank` | Enables deterministic heuristic reranking when true. |
| `debug` | Includes API trace details when true. |
| `min_score` | `/retrieve` only. Optional minimum evidence score after retrieval. |

Supported API filter fields currently include:

- `source_project`
- `source_system`
- `source_entity`
- `domain_tag`
- `schema_version`
- `security_classification`
- `event_timestamp_start`
- `event_timestamp_end`

The API maps `source_entity` to the local search CLI's `--source-table` argument because earlier CLI naming used table terminology.

## Response fields

`POST /documents/search` and `POST /retrieve` return:

| Field | Meaning |
| --- | --- |
| `status` | `ok` when evidence exists, `empty` when no evidence exists. |
| `query` | Normalized query echo. |
| `request_id` | Request ID from header or generated locally. |
| `trace_id` | Trace ID from header or generated locally. |
| `total_results` | Count of returned evidence records. |
| `results` | Retrieved evidence documents. |
| `debug_trace` | Optional trace when `debug=true`. |

Each retrieved document includes:

- `document_id`
- `text`
- `score`
- `metadata`
- `citation`
- `rerank_score`
- `rerank_explanation`

The citation contains lineage fields:

- `document_id`
- `source_project`
- `source_system`
- `source_entity`
- `source_record_id`
- `chunk_hash`
- `event_timestamp`

These fields are the bridge from an API response back to the source record and chunk artifact.

## Current execution backend

The API currently calls:

```text
src/project5_ai/api/search_service.py
```

That service builds and executes:

```text
scripts/search_vector_index.py
```

The subprocess call is executed without `shell=True`.

Current debug trace implementation value:

```text
local_cli_adapter
```

This is intentional for the current checkpoint. The CLI search path was implemented and validated before the API wiring, so the API adapter preserves a proven local retrieval behavior.

Future improvement:

- Refactor shared search logic into an in-process retrieval service.
- Keep the CLI as an operator smoke tool.
- Preserve the same API response contract.

## Failure behavior

Invalid request body:

- Returns HTTP 422 through FastAPI/Pydantic validation.
- The search handler is not executed.

Local search failure:

- Returns HTTP 503.
- Error detail includes:
  - `code="RETRIEVAL_FAILED"`
  - message from the local search failure
  - request ID
  - trace ID

Empty retrieval:

- Returns HTTP 200.
- `status="empty"`.
- `total_results=0`.
- `results=[]`.

Empty retrieval is not an exception. It means the evidence layer did not find usable context.

## Manual smoke checklist

Run from the repository root:

```bash
source .venv/bin/activate

python -m uvicorn project5_ai.api.app:app \
  --host 127.0.0.1 \
  --port 8005 \
  --log-level info
```

In another terminal:

```bash
curl -s http://127.0.0.1:8005/health | python -m json.tool

curl -s http://127.0.0.1:8005/index/status | python -m json.tool

curl -s -X POST http://127.0.0.1:8005/documents/search \
  -H 'Content-Type: application/json' \
  -H 'X-Request-ID: req_smoke_001' \
  -H 'X-Trace-ID: trace_smoke_001' \
  -d '{
    "query": "show Project 1 streaming events",
    "top_k": 5,
    "mode": "hybrid",
    "rerank": true,
    "debug": true,
    "filters": {
      "source_project": "project1"
    }
  }' | python -m json.tool
```

Expected current local result:

```text
/health -> 200
/index/status -> 200, status ok, document_count 2
/documents/search -> 200, status ok, total_results 2
/retrieve -> 200, status ok, total_results 2, no answer field
```

Retrieve smoke:

```bash
curl -s -X POST http://127.0.0.1:8005/retrieve \
  -H 'Content-Type: application/json' \
  -H 'X-Request-ID: req_retrieve_smoke_001' \
  -H 'X-Trace-ID: trace_retrieve_smoke_001' \
  -d '{
    "query": "show Project 1 streaming events",
    "top_k": 5,
    "mode": "hybrid",
    "rerank": true,
    "debug": true,
    "min_score": 0.1,
    "filters": {
      "source_project": "project1"
    }
  }' | python -m json.tool
```

For unmatched filters:

```bash
curl -s -X POST http://127.0.0.1:8005/documents/search \
  -H 'Content-Type: application/json' \
  -H 'X-Request-ID: req_smoke_empty_001' \
  -H 'X-Trace-ID: trace_smoke_empty_001' \
  -d '{
    "query": "show Project 4 anomalies",
    "top_k": 5,
    "mode": "hybrid",
    "rerank": true,
    "debug": true,
    "filters": {
      "source_project": "project4"
    }
  }' | python -m json.tool
```

Expected current local result:

```text
/documents/search -> 200, status empty, total_results 0
```

## Validation

Run:

```bash
python -m pytest tests/test_api_document_search.py -q -W error
python -m pytest tests/test_api_search_service.py -q
python -m pytest tests/test_api_index_status.py -q -W error
python -m pytest tests/test_api_health.py -q -W error
python -m pytest -q
python -m ruff check .
```

Expected current shape:

```text
6 passed
8 passed
5 passed
3 passed
519 passed
All checks passed!
```

## Cost controls

The current retrieval API path is free/local:

- No OpenAI API call.
- No paid LLM.
- No cloud vector database.
- No managed embedding service.
- No external network service.
- No credentials required for tests.

Any future LLM or managed vector provider must remain optional, configuration-driven, and excluded from the default test path.

## Operator notes

Do not commit generated runtime artifacts:

```text
data/generated/vector_index/
data/generated/state/
```

Before committing API or docs changes, check:

```bash
git status -sb
git diff --cached --name-only
```

Generated files must not appear as staged files.

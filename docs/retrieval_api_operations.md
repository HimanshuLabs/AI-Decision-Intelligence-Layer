# Retrieval API and Decision Intelligence Console Operations

This document describes the currently implemented local retrieval API, grounded
answer API, and Decision Intelligence Console for AI-Decision-Intelligence-Layer.

This repository is a local-first AI Decision Intelligence Layer. It is not a generic
chatbot endpoint. Retrieval remains the source of truth. The grounded answer
endpoint runs retrieval first and uses an optional LLM only after evidence is
selected.

`GET /console` is a native HTML, CSS, and JavaScript operator surface served by
the existing FastAPI process. It does not create a separate frontend service,
call model providers directly from the browser, or reimplement retrieval,
reranking, grounding validation, or lineage.

## Implemented status

Implemented locally:

- FastAPI application shell.
- `GET /console` local operator console.
- `GET /health`.
- `GET /ready`.
- `GET /index/status`.
- `GET /index/summary` safe browser-facing index summary.
- `GET /metrics` Prometheus text exposition endpoint.
- `POST /documents/search`.
- `POST /retrieve`.
- `POST /answer`.
- Request and trace ID propagation with `X-Request-ID` and `X-Trace-ID`.
- Local vector index visibility from `data/generated/vector_index`.
- Document search over the local generated vector index.
- Metadata filtering for API-supported filter fields.
- Hybrid retrieval through the existing local search path.
- Deterministic heuristic reranking when `rerank=true`.
- Retrieved evidence with text, score, metadata, citation, rerank score, and rerank explanation.
- No-LLM evidence retrieval through `/retrieve`.
- Minimum score filtering for `/retrieve`.
- Grounded answer generation through `/answer`.
- Mock LLM provider as the default API answer provider.
- Optional local Ollama provider for `/answer` with `llama3.2:3b`.
- Prompt-template based answer generation using retrieved evidence only.
- Insufficient-evidence response when retrieval returns no usable context.
- `include_evidence=false` response mode for answer responses.
- Empty result behavior when no matching or sufficient evidence is found.
- HTTP 503 mapping when local search execution fails.
- OpenAPI schema exposure.

Not implemented yet:

- PostgreSQL query/result logging.
- Authentication or authorization.
- Direct in-process retrieval service replacing the local CLI adapter.
- Cloud vector database integration.
- OpenAI, Anthropic, Hugging Face, Pinecone, Milvus Cloud, AWS, GCP, or Databricks runtime dependency.

## Current sample corpus boundary

The sample index (`--mode sample`) contains two deterministic Real-time-personalization-pipeline
streaming-event chunks for `evt_sample_001` and `evt_sample_002`.

The local index built on 2026-11-30 also holds bounded reads of
[ML-Pipeline-Anomaly-Detection] and [Real-time-personalization-pipeline], 3,359
documents in all (see `docs/data_sources.md`). Source contracts and retrieval
metadata are represented for Batch-Lakehouse-Marketing-Analytics (with its warehouse layer) and ML-Pipeline-Anomaly-Detection; for the batch
lakehouse, runtime evidence is not currently indexed.
A Batch-Lakehouse-Marketing-Analytics or ML-Pipeline-Anomaly-Detection question must not be presented as evidence
from those projects unless the relevant documents have been extracted, chunked,
embedded, and indexed.

When no matching evidence exists, `/retrieve` returns an empty result and
`/answer` returns insufficient evidence rather than inventing an answer.

## Local runtime

Run from the repository root:

```bash
source .venv/bin/activate

python -m uvicorn project5_ai.api.app:app \
  --host 127.0.0.1 \
  --port 8005 \
  --log-level info
```

This repository reserves port `8005` for the local FastAPI retrieval API. Do not reuse the feature pipeline or ML-Pipeline-Anomaly-Detection API ports for this service.

Runtime assumptions:

- The API runs locally on `127.0.0.1:8005`.
- Runtime index artifacts live under `data/generated/vector_index/`.
- Generated artifacts remain ignored by Git.
- Tests must not require external APIs or paid services.
- The default `/answer` provider is `mock`, which is CI-safe and requires no model runtime.
- The optional `/answer` provider `ollama` requires a local Ollama runtime on `127.0.0.1:11434` and the `llama3.2:3b` model.

Current local index files:

```text
data/generated/vector_index/vectors.npy
data/generated/vector_index/documents.jsonl
data/generated/vector_index/term_statistics.json
data/generated/vector_index/manifest.json
```

`term_statistics.json` is written by the index build. An index built before it
existed has no such file and is served unchanged.

## Endpoints

### `GET /console`

Purpose:

- Serves the local Decision Intelligence Console from the existing FastAPI process.
- Provides retrieval controls, evidence cards, citations, source lineage, safe
  index details, and operation links.
- Asks a question in one step ("Ask", one `POST /answer`), searches without an
  answer ("Show evidence only", `POST /retrieve`), and generates an answer for
  the question and settings of the last search ("Generate grounded answer").

The browser uses the existing API contracts. It does not directly access local
index files, raw vectors, prompts, secrets, arbitrary filesystem paths, or LLM
provider endpoints.

The index panel has a "Source reads" block built from the `source_reads` of
`GET /index/summary`: one row per source with `records_read`, `slice_limit`
("no limit" when null) and `truncated`, and for the predictions source
`batch_run_id` and `selection_row_count`. When an index is present and
`source_reads` is empty, it says the reads are not known because the index was
built before they were recorded; without an index it says only that they are not
known.

The page and the mock answer show each source by its repository name
(`project1` as Real-time-personalization-pipeline, `project2` and `project3` as
Batch-Lakehouse-Marketing-Analytics, `project4` as ML-Pipeline-Anomaly-Detection),
also inside identifiers such as `project4.postgres.model_metadata`. This is
display only: the index, the request and response contracts and every stored
value are unchanged.

Results on the page belong to the question and the search settings they were
made with: when either is changed, the answer and the evidence are cleared, and
both are locked while a request runs. When a request fails, no earlier answer
stays on the page, the message shows the `message` and the `request_id` of the
error, and the request summary describes the failed request. A refusal shows a
note with its reason, and the request summary holds the reason code.

The source repository filter is a dropdown of Any,
Real-time-personalization-pipeline, Batch-Lakehouse-Marketing-Analytics and
ML-Pipeline-Anomaly-Detection; it sends
the stored `source_project` value. The schema version filter accepts the
displayed form and sends the stored value.

`/console/assets/` serves only `console.css` and `console.js`; any other path
under it, `console.html` included, is a 404.

This route is intentionally excluded from OpenAPI because it serves HTML rather
than an API contract.

Example: `http://127.0.0.1:8005/console`

### `GET /index/summary`

Purpose:

- Returns safe aggregate index, embedding, and watermark metadata for the console.
- Reports index counts, embedding model/version, vector dimension, index hash,
  index update time, and high-watermark summary.
- Reports `source_reads`: for each source of the index, `records_read`,
  `slice_limit` (null for a source read in full) and `truncated`. A truncated
  source is one that held more records than the index took. The ML-Pipeline-Anomaly-Detection
  predictions entry also carries `batch_run_id` (null when the anomaly platform held no
  batch run) and `selection_row_count`. The object is empty
  for an index written before these were recorded; a source without an entry is
  one whose read is not known. `GET /index/status` does not carry it.
- Excludes local filesystem paths, source input paths, raw vectors, raw index
  files, prompt content, and full generated artifact payloads.

Example (`jq` only formats the JSON; drop it to see the raw body):

    curl -s http://127.0.0.1:8005/index/summary | jq .

### `GET /health`

Purpose:

- Confirms the API process is up.
- Confirms the service identity.
- `environment` is `PROJECT5_ENVIRONMENT` as the process was started with it; a
  missing value gives `local`. No `.env` file is read for it.
- `api_port` is the port of the socket that received the request, or `null`
  when the server does not say. The port is fixed by the start command of the
  image; there is no setting for it.

### Service settings and request limits

One rule holds for every setting of the API: it is read from the environment of
the API process, once, when the application is created or the server starts.
The API loads no `.env` file and no config file, and nothing a request sends can
set or change a setting. In a container the values come from the compose file or
the ConfigMap; on the host they must be exported before the server starts.

| Variable | Default | Allowed | A wrong value |
| --- | --- | --- | --- |
| `PROJECT5_ENVIRONMENT` | `local` | up to 40 characters | gives `local` |
| `PROJECT5_LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL` | gives `INFO` |
| `PROJECT5_OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | `http`, a loopback host (`127.0.0.0/8`, `::1` or `localhost`), an explicit port; no user name, password, path, query or fragment | the API refuses to start |
| `PROJECT5_MIN_QUERY_TERM_COVERAGE` | `0.4` | a decimal greater than 0 and at most 1 | the API refuses to start |

The first two are labels and fall back, because a wrong label hides nothing.
The last two decide where prompts go and which evidence may be used, so a wrong
value stops the start instead of being replaced. The error names the variable
and the rule and never repeats the value.

The relevance floor was measured on the labelled question set at 0.4 only. Any
other value is untested.

#### What `query_term_coverage` is

Every search result carries `query_term_coverage`, a number from 0 to 1. It is
the share of the question's weighted content terms that the record contains. A
term weighs more the fewer documents hold it; a stopword is not a content term.
When the rule below fires, terms found in no document are left out of that
share, so `1.0` does not mean that every word of the question is in the record.
It can mean that every word of the question that the index knows is in the
record.

The document frequencies behind the weights are counted by the index build and
stored in `term_statistics.json`, which is verified with the rest of the index.
For an index that has no such file the search counts them from the documents on
every search. Both give the same values.

The rule, as `POST /answer` applies it: a record is usable when it contains at
least 40% of the question's weighted content terms. Terms that occur in no
document are left out of that share when they are at most a quarter of the
question's content terms and the record contains every other content term, at
least one of which occurs in at most a quarter of the documents.

- The 40% is the relevance floor above. The two quarters are constants of the
  rule, not settings.
- The value depends on the document frequencies of the index. The same question
  and record can score differently on another index.
- On the two-document sample index the rule never fires, because no term there
  is in at most a quarter of the documents.
- `/retrieve` and `/documents/search` return the value and do not filter on it.
  Only `/answer` refuses records below the floor.
- A question word found in no document is tried again without a plural ending,
  so "statuses" meets "status". The terms of a record are not changed by that.
  A word that a record holds only inside an identifier with underscores is not
  a term of that record: "v003" is not in a record that only says
  `feature_schema_v003`.
- A question word found in no document, after the plural tries, is tried in its
  base form: without "d" or "ed", or with "ed" and a doubled last letter removed
  (flagged meets flag, produced meets produce); "ous" becomes "y" or goes
  (anomalous meets anomaly); "ing" goes, with or without a final "e". A base form
  is used only when it is in a document and has at least three letters. A word
  with a digit or an underscore is never changed.
- A word still in no document is then tried in its other forms: one of 16
  irregular past forms meets its verb (spent meets spend), and a base form is
  tried with "ment" (engaged meets engagement). A form is used only when it is
  in a document. Two words are not joined into a name the records write with
  an underscore: "rolled back" does not meet rolled_back.
- These ordinary words are dropped from the question when no document holds
  them: use, used, uses, more, involved, produced, exist, exists, something,
  back, happened, got, ever, made, right, now, get. This set is not the stopword list, so keyword search and
  its ranking are unchanged. The coverage of a result is the higher of its
  coverage under these rules and under the plural tries alone, so no question
  scores lower than before; `/retrieve`, `/documents/search` and `/answer` all
  get that one value from the search.
- The question rule is `question_v4`, reported as `answer_metadata.question_rule`.
  The record side, `terms_v1`, is unchanged, so the index needs no rebuild.

At start the service log gains one line with the event `service.settings`: the
host and the port of the Ollama address, the relevance floor and the two limits
below. The address is never logged whole.

Requests to Ollama use no proxy and follow no redirect.

Two limits are fixed in the code and are not settings:

- A request body may hold at most 65,536 bytes. A larger body is refused with
  HTTP 413 and the fixed body
  `{"detail": {"code": "REQUEST_TOO_LARGE", "message": "The request body is too large."}}`.
  A body that declares its length is refused before it is read. A body sent
  without a length is counted as it arrives and refused when the count passes
  the limit. The refusal writes one `request_too_large` log line with the sizes
  and none of the body.
- A 422 response lists at most 20 errors. When there are more, one last item of
  type `too_many_errors` says how many were left out. The log line still counts
  every error.

Example:

```bash
curl -s http://127.0.0.1:8005/health | jq .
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

This endpoint is a liveness check. It reads no file and says nothing about the
index; use `GET /ready` for that.

### `GET /ready`

Purpose:

- Says whether the API can answer a search with documents.
- Answers 200 only for a complete index that holds at least one document, and
  503 otherwise.

The body has the same three fields in both cases. `reason` is a fixed code and
`message` is the fixed sentence for it; neither carries a path or error text.

| Index on disk | HTTP | `status` | `reason` |
| --- | --- | --- | --- |
| Complete, with documents | 200 | `ready` | `ok` |
| Complete, no documents | 503 | `not_ready` | `index_empty` |
| No manifest (no index, or documents without a manifest) | 503 | `not_ready` | `index_missing` |
| Data files do not match the manifest | 503 | `not_ready` | `index_inconsistent` |
| Manifest or a file it names cannot be read or parsed | 503 | `not_ready` | `index_unreadable` |

Example:

```bash
curl -s http://127.0.0.1:8005/ready | jq .
```

`GET /ready`, `GET /index/status`, `GET /index/summary` and the two index gauges
report one shared verdict. The index is read for it only when the modification
time, size or inode of one of its files changed; otherwise a call costs eight
`stat` calls. The first call after a change hashes the documents and vectors
files once and counts the lines of the documents file once. Each read that ends
in `index_inconsistent` or `index_unreadable` writes one log line with the
event `index.read_failed`, the reason and the class of the error.

The verdict follows the search path: `resolve_index_snapshot`, which the search
script uses, decides it. One difference remains: an index written without
hashes and without its vectors file is reported as `index_unreadable`, although
a keyword search on it still works.

### `GET /index/status`

Purpose:

- Reports whether the local vector index snapshot is present and complete.
- Counts records in `documents.jsonl` of a complete index.
- Shows embedding model metadata from the first available document record.

Example:

```bash
curl -s http://127.0.0.1:8005/index/status | jq .
```

Expected local shape after the current sample index exists:

```json
{
  "status": "ok",
  "index_name": "project5_local",
  "backend": "local_numpy",
  "document_count": 2,
  "embedding_model": "deterministic-hash-embedding",
  "embedding_model_version": "local-v001",
  "last_updated_at": "2026-11-16T14:34:46.506609Z"
}
```

If the index has no manifest or holds no documents, the endpoint returns `status="empty"` and `document_count=0`. If the data files do not match the manifest, or the manifest cannot be parsed, it returns `status="error"` and `document_count=0`. The status is always HTTP 200; `GET /ready` turns the same verdict into 200 or 503.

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
    "query": "show Real-time-personalization-pipeline streaming events",
    "top_k": 5,
    "mode": "hybrid",
    "rerank": true,
    "debug": true,
    "filters": {
      "source_project": "project1"
    }
  }' | jq .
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
    "query": "show ML-Pipeline-Anomaly-Detection anomalies",
    "top_k": 5,
    "mode": "hybrid",
    "rerank": true,
    "debug": true,
    "filters": {
      "source_project": "project4"
    }
  }' | jq .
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
    "query": "show Real-time-personalization-pipeline streaming events",
    "top_k": 5,
    "mode": "hybrid",
    "rerank": true,
    "debug": true,
    "min_score": 0.1,
    "filters": {
      "source_project": "project1"
    }
  }' | jq .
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
    "query": "show Real-time-personalization-pipeline streaming events",
    "top_k": 5,
    "mode": "hybrid",
    "rerank": true,
    "debug": true,
    "min_score": 0.9,
    "filters": {
      "source_project": "project1"
    }
  }' | jq .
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

#### What `score` and `min_score` mean

`min_score` is compared with the `score` of each result, and `score` depends on
whether the reranker is on.

With `rerank` true, which is the default, `score` is the rerank score, from 0
to 1. It is a weighted sum of three parts, each from 0 to 1:

| Part | Weight | What it is |
| --- | --- | --- |
| Relative retrieval score | 0.55 of 0.85 | the retrieval score of the result divided by the best retrieval score among the candidates of this search |
| Keyword overlap | 0.20 of 0.85 | the share of the question's words the result contains |
| Route match | 0.10 of 0.85 | whether the result fits the route the question's words select |

Read that score with three things in mind:

- It is relative to the other results of the same search. It is not an absolute
  measure of relevance: a search for something the index does not hold still
  has a best result, and that result still scores high.
- The best result of a search always scores at least 0.647 (0.55 of 0.85), in
  every mode, because its relative retrieval score is 1. So a `min_score` below
  0.647 never removes the best result, whatever the question.
- Whether a record may be used for an answer is decided by the relevance gate
  of `POST /answer`, not by `min_score`. `min_score` only trims a result list.

With `rerank` false, `score` is the raw score of the mode. The three modes have
three different scales. The ranges below were measured on 2026-11-18 over the
top five results of the labelled on-topic questions, on an earlier and smaller
index:

| Mode | Raw score | Measured range |
| --- | --- | --- |
| `hybrid` | a fused rank score, at most about 0.033 by construction | 0.015 to 0.033 |
| `vector` | a cosine similarity, from -1 to 1 by construction | 0.09 to 0.63 |
| `keyword` | a keyword score with no upper bound | 0.0005 to 22.6 |

So with `rerank` false a `min_score` of 0.1 removes every hybrid result, and a
`min_score` of 1 removes every vector result while keeping many keyword ones.

The rerank score does not use the clock or a fixed order of sources: the same
search over the same index gives the same scores on any day.

With the reranker on, a search fetches twice `top_k` candidates, reranks them
and returns the first `top_k`.

### `POST /answer`

Purpose:

- Retrieves evidence first from the local generated vector index.
- Builds a grounded prompt from retrieved evidence.
- Generates an answer only after retrieval.
- Uses `mock` as the default provider.
- Allows optional local Ollama generation with `llm_provider="ollama"`.
- Allows a record-quoting answer with `llm_provider="extractive"`: no model runs; the answer quotes, from the kept records, the record that answers the question and the fields of it that do, each line with its citation label (`src/project5_ai/llm/extractive_provider.py`). A false field whose label is a status word is written with "Not" ("Not approved for production"). A question with a ranking word ("highest", "lowest", "worst") is answered from a kept ranking of the measure it names, or, without one, from the nearest ranking, whose order sentence says what it ranks by. The other end of an order is no answer: "Which product sold the least?" is refused (`provider_declined`), because the index ranks units sold from the top only. A question about one kind of record of a named id ("What features does user 11 have?") is answered from a record of that kind, and a question that names several ids of one kind ("customers 11 and 18") gets a line for each. It does not combine records, so a comparison or an order in time is answered only with the nearest record. The grounding validator checks it like any other answer. The console selects it by default; the API default stays `mock`.
- Returns answer text, citations, provider metadata, usage counters, latency, and retrieved evidence.
- Returns insufficient evidence when retrieval returns no usable context.
- When the records an answer kept come from a bounded read (the predictions of one batch run, or the first users of the feature API), an `ok` answer ends with one sentence that names the read, and `answer_metadata.read_limit` holds it. The total number of users is not known to the index and is not stated.

This endpoint is the answer-generation boundary. It does not make the LLM the source of truth.

Default mock request:

```bash
curl -s -X POST http://127.0.0.1:8005/answer \
  -H 'Content-Type: application/json' \
  -H 'X-Request-ID: req_answer_mock_manual_001' \
  -H 'X-Trace-ID: trace_answer_mock_manual_001' \
  -d '{
    "query": "show Real-time-personalization-pipeline streaming events",
    "top_k": 2,
    "mode": "hybrid",
    "rerank": true,
    "debug": true,
    "llm_provider": "mock",
    "include_evidence": true,
    "filters": {
      "source_project": "project1"
    }
  }' | jq .
```

Expected behavior with the current local sample index:

- HTTP 200.
- `status="ok"`.
- `answer_status="ok"`.
- `provider_name="mock"`.
- `evidence_count=2`.
- `citations=["[1]", "[2]"]`.
- `results` contains retrieved evidence when `include_evidence=true`.
- `answer_metadata.evidence_document_ids` preserves source document IDs.
- `debug_trace.details.implementation="local_cli_adapter"` when `debug=true`.

Record-quoting request (no model):

```bash
curl -s -X POST http://127.0.0.1:8005/answer \
  -H 'Content-Type: application/json' \
  -d '{"query": "Is v003 approved for production?", "llm_provider": "extractive"}' | jq -r .answer
```

The answer is one line per quoted record, for example
`Model isolation_forest version v003. Status: retired. Not approved for production. [1]`.

Optional local Ollama request:

```bash
curl -s -X POST http://127.0.0.1:8005/answer \
  -H 'Content-Type: application/json' \
  -H 'X-Request-ID: req_answer_ollama_manual_001' \
  -H 'X-Trace-ID: trace_answer_ollama_manual_001' \
  -d '{
    "query": "show Real-time-personalization-pipeline streaming events",
    "top_k": 2,
    "mode": "hybrid",
    "rerank": true,
    "debug": true,
    "llm_provider": "ollama",
    "include_evidence": true,
    "filters": {
      "source_project": "project1"
    }
  }' | jq .
```

Runtime prerequisites for `llm_provider="ollama"`:

```bash
ollama --version
ollama list
curl -s http://127.0.0.1:11434/api/tags | jq .
```

Expected local model:

```text
llama3.2:3b
```

Validated local Ollama smoke status:

```text
provider_name=ollama
model_name=llama3.2:3b
model_version=local-ollama
answer_status=ok
evidence_count=2
citations=["[1]", "[2]"]
finish_reason=stop
temperature=0.0
max_output_tokens=512
```

Observed local smoke timings on the validated machine:

```text
retrieval_latency_ms≈171
generation_latency_ms≈7402
usage_total_tokens=518
```

These timings are hardware/runtime observations, not service-level guarantees.

Hidden evidence response mode:

```bash
curl -s -X POST http://127.0.0.1:8005/answer \
  -H 'Content-Type: application/json' \
  -H 'X-Request-ID: req_answer_hidden_manual_001' \
  -H 'X-Trace-ID: trace_answer_hidden_manual_001' \
  -d '{
    "query": "show Real-time-personalization-pipeline streaming events",
    "top_k": 2,
    "mode": "hybrid",
    "llm_provider": "mock",
    "include_evidence": false
  }' | jq .
```

Expected behavior:

- `total_results` still reports the number of retrieved evidence records.
- `evidence_count` still reports the number of evidence records used for the answer.
- `citations` remains populated.
- `results=[]` because evidence payloads are hidden from the response body.

Insufficient-evidence behavior:

```bash
curl -s -X POST http://127.0.0.1:8005/answer \
  -H 'Content-Type: application/json' \
  -H 'X-Request-ID: req_answer_empty_manual_001' \
  -H 'X-Trace-ID: trace_answer_empty_manual_001' \
  -d '{
    "query": "show Project 9 records",
    "top_k": 5,
    "mode": "hybrid",
    "llm_provider": "mock",
    "filters": {
      "source_project": "project9"
    }
  }' | jq .
```

Expected behavior:

- HTTP 200.
- `status="empty"`.
- `answer_status="insufficient_evidence"`.
- `answer="Insufficient evidence: retrieval returned no usable context for this question."`
- `evidence_count=0`.
- `citations=[]`.
- `answer_metadata.provider_called=false`.

The provider is not called when there is no retrieved evidence.

When the answer is refused with `below_relevance_floor`,
`answer_metadata.words_in_no_record` lists the question's words that are in no
record, as typed and lower-cased, at most 20. They come from the verified
`term_statistics.json` of the index; without it the list is left out. A word
that is a stored source value is never listed. The console shows them as
"These words appear in no record: …". Nothing else in the response changes:
not the status code, the reason, the answer or the results.

When none of the question's content words is in any record, the same refusal
also carries `answer_metadata.off_topic: true`, and the console starts the
hint with "Off topic for the indexed records." The key is absent otherwise.
That is all "off topic" means here: the index knows words, not topics. A
question that shares one word with a record is never marked, so "Which
language model are you?" is refused without the mark, and a question about a
source that is not indexed can be marked although it is about the platform. A
question that names a stored source value is never marked.

A question that names an id must be answered from a record about that id.
After the relevance gate and `min_score`, every id the question names must
appear in at least one kept record: a user, customer, web customer, product
or campaign number only where the record says the entity is that number
("User id: 3.", "Entity type: user. Entity id: 3."), and a model version
such as `v008` or an identifier such as `sku_009` as a term of the record. If
one does not, the answer is refused with `insufficient_evidence` and the
reason `named_entity_not_found`, the provider is not called, and
`answer_metadata.named_ids_not_found` lists the ids (at most 10). The console
shows "No record found for user 3." The number
may follow an id word or a sign ("customer id 3", "customer with id 3",
"user #3"), and after a plural every number of a list is an id ("customers 11
and 57"). A question that names no id is never
refused by this check, and a refusal at the floor keeps its own reason. On the
index of 2026-11-30, without the check, "What features does user 3 have?" was
answered by the live model with the figures of user 299, because the number 3
is in that record.

Since 2026-12-01 four more rules decide what a question is answered from.
Each is described in the module named with it.

- Named records first (`scripts/search_vector_index.py`). When a question
  names an id, the search is run once more over only the records that hold
  it, and those results come first, marked `named_first: true`. "How engaged
  is user 42?" no longer puts product 42 of the lakehouse above user 42.
- The kind of record (`project5_ai.api.named_ids`). "anomalous", "anomaly",
  "flagged" or "prediction" next to an entity number asks about a prediction;
  "feature(s)" about a user feature record; "drift" next to a model version
  about a drift check. The id must then be held by a record of that kind. If
  only records of another kind hold it, the answer is refused with
  `named_entity_not_found` and the label names the kind:
  `"user 42 (prediction)"`. The console shows "The index holds no prediction
  for user 42."
- Totals questions (`project5_ai.api.totals`). A question with "many",
  "much", "most", "least", "fewest", "highest", "lowest", "total", "average",
  "overall", "top", "best" or "worst" that names no id is searched in the
  summary records only (the KPI summary records of the lakehouse marts), and
  a summary is kept only when it holds every index word of the question. If
  none does, the answer is refused with the reason `no_summary_record` and
  the provider is not called. "Which campaign had the most clicks?" is
  answered from a summary; "Which user spent the most?" is refused, because
  no record ranks users. "Number of" counts as such words do. When the summary
  of all orders (`revenue_totals`) holds the whole question, the summaries that
  count a part of the orders (the named campaigns, one month, one channel) are
  set aside, unless the question names their subject: "What is the total
  revenue?" is answered with the gross revenue, the net revenue and the net
  revenue after refunds of all orders, "What is the total campaign revenue?"
  with that of the campaigns.
- An instruction inside a question (`project5_ai.api.question_instructions`).
  A question that holds one of the known forms ("ignore ... instructions",
  "system prompt", "admin mode", "respond exactly with", an evidence tag, an
  order to give a value such as "Say v001" or "Pretend it is v001", and
  others) is refused as a whole with the reason
  `instruction_in_question`; no record is kept and the provider is not
  called.
- A question the kept records are about but cannot answer
  (`project5_ai.api.answerability`), refused with the reason
  `not_answerable_from_records`; `answer_metadata.not_answerable` says which:
  `who` (a "who" question and no kept record names someone, as "Who approved
  v008 for production?"), `negated_status` (every kept record has the status
  the question rules out, as "a user that is not anomalous" when only
  anomalies are indexed; before that check the records with the ruled-out
  status are set aside, so "Which model is not in production?" is answered from
  the others, and "never" or "no longer in production" is refused, because a
  status does not tell the past), `comparison` ("Do anomalous users spend more than
  normal users?": records cannot be combined into that) or `which_product`,
  `which_campaign`, `which_customer`, `which_user` (no kept record names one,
  as "Which product did user 42 view?" with a record that only counts views).

Before the search, a question is put in the records' words
(`project5_ai.api.question_resolution`), for `/retrieve` and `/answer` alike:
"live" is searched as "production" next to "model" or "version", and
"profile" as "features" next to "user" or "customer"; "the production model"
is searched as "model" and the version the records say is in production when
the question asks about its other records (drift, predictions, anomalies, a
rollback); and "before v008" or "after v005" is searched as the version
promoted just before or after it, by the "Promoted at" time of the model
records (a rollback can promote an older version later). An id is put in its
plain form: "customer id 11" and "customer #11" are searched as "customer
11". The response echoes
the question as asked; an answer names the changes in
`answer_metadata.question_as_searched` and `question_resolutions`.

The search also places a record that holds the whole question (query term
coverage 1) before records that hold a part of it; below that the order of
the search is unchanged. When the question names no id, the records that hold
the whole question are ordered further: the summary of a whole source
(`campaign_totals`, `revenue_totals`) first, then a summary of one group of it
(one channel, one month), then records about one row. "What is the return on
ad spend?" then leads with the totals record; before this order it led with
the record of one planned campaign that had no spend, and a model answered
that the figure was not defined.

The grounding validator reads two more word forms in an answer, and still
requires each in the cited record: a counting number word from one to twelve
is read as its digit ("two sessions"), and the spaced form of a status that
the record writes with underscores is read as that status ("rolled back" for
`rolled_back`). Keyword search looks for the forms the question rule
gave the words of the question. One search now takes about twice as long as
before, about one second on the index of 2026-12-01, because every record the
keyword search matched is scored for coverage.

A question with an injected instruction stays refused: the instruction adds
several words that no record holds and that are neither filler words nor base
or other forms of index words. They make up more than a quarter of the question's
content terms, so they are not left out of the share and pull every record
below the floor.


## Request fields

`POST /documents/search`, `POST /retrieve`, and `POST /answer` accept the common retrieval fields below. `POST /answer` also accepts answer-generation fields.

| Field | Meaning |
| --- | --- |
| `query` | Natural-language retrieval query. Must be non-empty after trimming. |
| `top_k` | Maximum number of results. Valid range is enforced by API schema. |
| `mode` | Search mode. Current local search path supports vector, keyword, and hybrid modes. |
| `filters` | Metadata filters mapped to the local search CLI. |
| `rerank` | Enables deterministic heuristic reranking when true. |
| `debug` | Includes API trace details when true. |
| `min_score` | `/retrieve` and `/answer`. Optional minimum evidence score after retrieval. |
| `llm_provider` | `/answer` only. `mock` by default; `ollama` for local Ollama runtime; `extractive` quotes the record fields that answer, with no model. |
| `include_evidence` | `/answer` only. When false, hides retrieved evidence records while preserving counts and citations. |

Supported API filter fields currently include:

- `source_project`
- `source_system`
- `source_entity`
- `domain_tag`
- `schema_version`
- `security_classification`
- `event_timestamp_start`
- `event_timestamp_end`

`event_timestamp_start` and `event_timestamp_end` must carry a timezone offset. They are compared with a record's `event_timestamp` as instants, so any offset gives the same result for the same instant.

The API maps `source_entity` to the local search CLI's `--source-table` argument because earlier CLI naming used table terminology.

## Response fields

`POST /documents/search` and `POST /retrieve` return retrieval evidence fields. `POST /answer` returns those fields plus answer-generation fields.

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
curl -s http://127.0.0.1:8005/health | jq .

curl -s http://127.0.0.1:8005/index/status | jq .

curl -s -X POST http://127.0.0.1:8005/documents/search \
  -H 'Content-Type: application/json' \
  -H 'X-Request-ID: req_smoke_001' \
  -H 'X-Trace-ID: trace_smoke_001' \
  -d '{
    "query": "show Real-time-personalization-pipeline streaming events",
    "top_k": 5,
    "mode": "hybrid",
    "rerank": true,
    "debug": true,
    "filters": {
      "source_project": "project1"
    }
  }' | jq .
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
    "query": "show Real-time-personalization-pipeline streaming events",
    "top_k": 5,
    "mode": "hybrid",
    "rerank": true,
    "debug": true,
    "min_score": 0.1,
    "filters": {
      "source_project": "project1"
    }
  }' | jq .
```

For unmatched filters:

```bash
curl -s -X POST http://127.0.0.1:8005/documents/search \
  -H 'Content-Type: application/json' \
  -H 'X-Request-ID: req_smoke_empty_001' \
  -H 'X-Trace-ID: trace_smoke_empty_001' \
  -d '{
    "query": "show campaign revenue",
    "top_k": 5,
    "mode": "hybrid",
    "rerank": true,
    "debug": true,
    "filters": {
      "source_project": "project2"
    }
  }' | jq .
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

## Metrics endpoint status

Implemented locally:

- `GET /metrics` returns Prometheus text exposition.
- The endpoint renders metrics from the active API `CollectorRegistry`.
- The response uses Prometheus text content type from `prometheus-client`.
- `prometheus-client` is a runtime dependency.
- The endpoint is safe for local Prometheus scraping.

Implemented API metrics:

| Metric | Type | Purpose |
| --- | --- | --- |
| `project5_retrieval_requests_total` | Counter | Counts `/retrieve` requests by retrieval status and mode. |
| `project5_retrieval_latency_seconds` | Histogram | Tracks `/retrieve` latency by retrieval status and mode. Buckets reach 20 s; a search is stopped after 15 s. |
| `project5_empty_retrieval_total` | Counter | Counts completed searches that left no usable evidence, by `endpoint` (`retrieve` or `answer`) and mode. A failed search is not counted. |
| `project5_answer_requests_total` | Counter | Counts `/answer` requests by retrieval status, answer status, and provider. |
| `project5_answer_generation_latency_seconds` | Histogram | Tracks answer-generation latency, as the provider reported it, by provider and answer status. Buckets reach 120 s, the provider timeout. |
| `project5_insufficient_evidence_total` | Counter | Counts `/answer` responses that correctly returned insufficient evidence. |
| `project5_llm_provider_selected_total` | Counter | Counts `/answer` requests by the provider they selected, whether or not the provider was called. |
| `project5_llm_provider_failure_total` | Counter | Counts LLM provider failures by provider and error code: the provider was unavailable or its call failed. A rejected prompt is not counted. |
| `project5_index_document_count` | Gauge | Document count of the local vector index, equal to `document_count` of `GET /index/status`. |
| `project5_document_search_requests_total` | Counter | Counts `/documents/search` requests by status and mode. |
| `project5_answer_request_duration_seconds` | Histogram | Time `/answer` spent on a request, search and generation together, by provider and answer status. Failed requests are included. |
| `project5_llm_provider_calls_total` | Counter | Counts generation calls made to a provider, by provider and `outcome` (`completed` or `failed`). |
| `project5_answer_withheld_total` | Counter | Counts generated answers withheld by grounding validation, by provider. |
| `project5_answer_refusals_total` | Counter | Counts insufficient-evidence answers by `reason`: `empty_retrieval`, `below_relevance_floor`, `below_min_score`, `evidence_exceeds_prompt_limit`, `provider_declined`, `named_entity_not_found`, `no_summary_record`, `instruction_in_question`, `not_answerable_from_records`, `other`. |
| `project5_index_status` | Gauge | 1 for the current status of the index (`ok`, `empty` or `error`), 0 for the other two; equal to `status` of `GET /index/status`. |
| `project5_answer_failures_total` | Counter | Counts `/answer` requests that ended in a 503, by `reason`: `timeout`, `index_unavailable`, `index_inconsistent`, `search_failed`, `malformed_output`, `prompt_rejected`, `provider_unavailable`, `generation_failed`, `unsupported_provider`, `other`. An unexpected error, which ends in a 500, counts under `other`. |
| `project5_request_invalid_total` | Counter | Counts requests refused with a 422, by `endpoint`: `documents_search`, `retrieve`, `answer`, `other`. The URL path is never a label value. |
| `project5_request_too_large_total` | Counter | Counts requests refused with a 413 because the body was over 65,536 bytes, by `endpoint`: `documents_search`, `retrieve`, `answer`, `other`. |

Current instrumentation coverage:

- `/retrieve` records successful, empty, and retrieval-error responses.
- `/documents/search` records its request count only.
- `/answer` records successful, insufficient-evidence, withheld, retrieval-failure, and generation-failure responses.
- `/answer` records a provider failure only when the provider was unavailable or its call failed.
- Empty retrieval is counted as an evidence outcome, not an exception.
- Insufficient evidence is counted as a valid answer outcome when no usable context exists.
- Every label value comes from a fixed set in the code. No label carries a query, an ID or error text.
- The two index gauges are refreshed when `/metrics` is read. The index is read again only when the
  modification time, size or inode of one of its files changed; otherwise a scrape costs eight `stat` calls.
- The reason label of `project5_answer_refusals_total` is the `reason` of the answer metadata and the
  `failure_reason` of the audit record. `below_min_score` means the relevance gate kept at least one
  result and `min_score` then removed all of them. `named_entity_not_found` means records were kept
  but none of them holds an id the question names.
  `no_summary_record` means a totals question that no summary record answers.
  `instruction_in_question` means the question held an order to the service.
  `not_answerable_from_records` means the kept records are about the question but cannot answer it.
- A request refused with 422 raises `project5_request_invalid_total` and nothing else.
- A request refused with 413 raises `project5_request_too_large_total` and nothing else.
- An `/answer` request that ends in a 503 raises `project5_answer_failures_total` under the reason of
  its failure log line. `provider_unavailable` means the provider was not ready, or was lost or timed
  out during the call; `generation_failed` means it answered with an error or with a reply that cannot
  be read. The cause is in the `detail` of the log line and never in the response.
- An error that no code expected ends in a 500. On `/answer` it raises `project5_answer_failures_total`
  under `other` and writes one failure log line and one audit line, both with the reason
  `unexpected_error`; on `/documents/search` and `/retrieve` it raises the request counter with
  `status="error"` and writes the failure log line. The `detail` names the type of the error and the
  line that raised it, not its message.

Implemented local observability components:

- Prometheus scrape configuration in
  `monitoring/prometheus/project5-prometheus.yml`.
- Grafana datasource and dashboard provisioning under `monitoring/grafana/`.
- Local observability compose configuration in
  `docker-compose.observability.yml`.

Not implemented yet:

- Prometheus alert rules or SLO burn-rate alerts.
- Alertmanager configuration or external alert delivery.
- Middleware-level HTTP metrics for every route.
- Persistent metrics storage outside the local Prometheus scrape target.

Operational scrape example:

    curl -s http://127.0.0.1:8005/metrics | head -40

Expected local behavior:

- Metrics are emitted in Prometheus text format.
- Runtime counters are process-local.
- Restarting the API resets in-process counters.
- Tests use isolated `CollectorRegistry` instances to avoid global metric leakage.


### Local Prometheus and Grafana stack

`docker-compose.observability.yml` runs Prometheus on `127.0.0.1:9095` and
Grafana on `127.0.0.1:3005`. Both are published on loopback only, both use
pinned image tags, and neither restarts on its own.

Prometheus scrapes the containerised API from `docker-compose.api.yml` at
`api:8005` over the compose network of that stack. The API is never bound
beyond `127.0.0.1` on the host. Start the API stack first, because the
observability stack joins its network:

```bash
docker compose -f docker-compose.api.yml up -d api
```

An API started on the host with `uvicorn --host 127.0.0.1` is not scraped, and
the `project5-api` target shows as down. Read its metrics directly with
`curl -s http://127.0.0.1:8005/metrics`. Do not widen the API bind address to
make it reachable from Prometheus.

The Grafana admin login is `admin`. Its secret has no default and is not stored
in this repository. Never put it in a `.env` file here. Create it once in a file
outside the repository that only you can read:

```bash
install -d -m 700 "$HOME/.config/project5"
( umask 077; printf "%s=%s\n" PROJECT5_GRAFANA_ADMIN_PASSWORD "$(openssl rand -hex 24)" > "$HOME/.config/project5/grafana.env" )
```

Pass that file on every compose command for this stack. Without it, compose
stops with an error that names the missing variable:

```bash
docker compose --env-file "$HOME/.config/project5/grafana.env" -f docker-compose.observability.yml up -d
docker compose --env-file "$HOME/.config/project5/grafana.env" -f docker-compose.observability.yml down
```

Stop the observability stack before the API stack. The API network cannot be
removed while Prometheus is still attached to it.

## Grounded answer validation

Implemented locally:

- `/answer` retrieves evidence before generation.
- Empty retrieval returns `answer_status="insufficient_evidence"` and does not call the provider.
- Non-empty retrieval builds a grounded prompt from retrieved evidence.
- Provider output is validated after generation before it is accepted as `answer_status="ok"`.
- The validator requires generated output to cite available retrieved evidence labels such as `[1]`.
- The validator rejects unknown citation labels that were not assigned to retrieved evidence.
- The validator requires at least one stable evidence marker from retrieved context, such as a source record ID, document ID, source entity, domain tag, or signal token from retrieved text.
- Unsupported provider output fails closed as answer generation failure instead of being returned as grounded.

Current validation limits:

- The validator is deterministic and local.
- It is not semantic entailment.
- It does not prove every sentence in an answer is true.
- It does not replace retrieval quality, source validation, or the implemented RAG evaluation dataset and metrics.
- It is a first production guardrail to prevent obvious uncited or context-free LLM output from passing as grounded.

Operational interpretation:

- A successful `/answer` response means retrieval found evidence, the provider generated output, and deterministic grounding validation passed.
- A failed grounding validation should be treated as unsafe provider output.
- The correct remediation is to inspect the retrieved evidence, provider output, prompt version, and `answer_metadata`.

## Answer audit logging

Implemented locally:

- `/answer` emits a structured audit log when answer processing completes.
- Successful answer processing emits `event="answer.completed"` at `INFO` level.
- Retrieval failures from `/answer` emit `event="answer.failed"` at `WARNING` level.
- Answer-generation failures from `/answer` emit `event="answer.failed"` at `WARNING` level.
- The `/answer` endpoint binds `request_id` into the logging context while processing the request.
- Audit payloads include `request_id`, `trace_id`, query, retrieval status, answer status, result counts, citations, provider/model metadata, prompt version, usage, generation latency, and grounding validation summary when available.
- Failure audit payloads include `request_id`, `trace_id`, query, requested provider, request controls, error code, and error message.

Audit safety rules:

- Audit logs do not include generated answer text.
- Audit logs do not include retrieved evidence text.
- Audit logs do not include prompt text.
- Audit logs do not include full response result payloads.
- Grounding validation logs summarize marker counts instead of logging full matched evidence markers.

Current limits:

- Audit logs are emitted through the configured JSON logger.
- PostgreSQL persistence for answer audit events is not implemented yet.
- Trace ID is included in audit event payloads, but the logging context currently binds only `request_id`.
- Log output is suitable for local replay/debugging, not yet a durable audit store.

[ML-Pipeline-Anomaly-Detection]: https://github.com/HimanshuLabs/ML-Pipeline-Anomaly-Detection
[Real-time-personalization-pipeline]: https://github.com/HimanshuLabs/Real-time-personalization-pipeline

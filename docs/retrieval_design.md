# Retrieval Engine Design

## Status

Implemented locally:

- Retrieval request and response contracts.
- Query embedding through the provider abstraction.
- Vector search through the vector store abstraction.
- Metadata equality filters.
- Top-k retrieval.
- Minimum similarity score filtering.
- Retrieved chunks with source citations.
- Retrieval trace IDs.
- Embedding, vector search, and total latency tracking.
- Empty retrieval response when no usable evidence is found.
- FastAPI application shell.
- `GET /health`.
- `GET /index/status`.
- `POST /documents/search`.
- `POST /retrieve` no-LLM evidence endpoint.
- Local CLI-backed document search service for the API.
- Hybrid vector and keyword search through the local search path.
- Deterministic heuristic reranking through the local search path.
- API debug trace for document search and retrieve.
- Minimum score filtering for retrieve responses.
- HTTP 503 mapping for retrieval execution failures.
- Provider-neutral LLM contracts.
- Grounded prompt templates for retrieved evidence.
- Mock LLM provider for deterministic local and CI answer tests.
- Optional local Ollama provider using `llama3.2:3b`.
- Grounded answer service from `RetrieveResponse` to cited answer output.
- `POST /answer` grounded answer API endpoint.
- `AnswerRequest` and `AnswerResponse` API schemas.
- Insufficient-evidence answer behavior when retrieval returns no usable context.

Not implemented yet:

- Query cache.
- PostgreSQL persistence for retrieval logs.
- Authentication or authorization.
- Direct in-process API retrieval service replacing the local CLI adapter.

## Design principle

Retrieval is the evidence layer. The optional LLM answer layer must not be treated
as a database and must not answer from memory. The implemented `/answer` path
runs retrieval first, builds a grounded prompt from retrieved evidence, and only
then calls the selected provider. The runtime sequence is:

```text
natural-language query
        ↓
RetrievalRequest
        ↓
query embedding provider
        ↓
VectorSearchRequest
        ↓
vector store search
        ↓
metadata + score filtering
        ↓
RetrievedChunk records
        ↓
citations and retrieval trace
        ↓
`/retrieve` evidence response or `/answer` grounded answer layer

If retrieval returns no usable chunks, `/answer` returns an insufficient-evidence
response and does not call the selected provider.

Engine boundary

The retrieval engine is implemented in:

src/project5_ai/retrieval/engine.py

The public contracts are implemented in:

src/project5_ai/retrieval/models.py

The engine depends only on stable abstractions:

EmbeddingProvider
VectorStore
RetrievalRequest
RetrievalResponse

It does not depend on OpenAI, Hugging Face, Chroma, FAISS, Pinecone, Milvus, or
any paid/cloud SDK. This keeps tests local-first and repeatable.

Query embedding

For each request, the engine creates an EmbeddingRequest with:

input_id: retrieval trace ID
text: user query
metadata:
retrieval trace ID
original query
metadata filters

The configured EmbeddingProvider returns an EmbeddingResult containing:

query vector
provider name
model name
model version
embedding dimension
text hash
embedding metadata

The current validated path uses the deterministic local embedding provider. That
provider is suitable for tests and local pipeline validation. It is not claimed
as a production semantic model.

Vector search

The engine converts retrieval filters into a VectorStoreFilter and submits a
VectorSearchRequest containing:

query vector
top-k
metadata filters
include-vectors flag

The current local backend is LocalNumpyVectorStore.

The engine receives VectorSearchResult records and converts usable records into
RetrievedChunk records. A result is usable only when it has non-empty text and
passes the configured score threshold.

Metadata filtering

Checkpoint 15 supports equality filters through a simple mapping:

{"source_project": "project1"}

These are converted into vector store metadata equality conditions. This is
enough for local retrieval validation and for proving the separation between
semantic search and structured metadata constraints.

Planned later:

range filters for timestamps
multiple-value filters
domain routing
source security filters
query parser for common filter phrases
Score threshold

RetrievalRequest.min_score is applied after vector search.

If min_score is not provided, all returned vector results with usable text are
kept.

If min_score is provided, results below the threshold are discarded.

When all candidates are discarded, the response status is empty.

This behavior is intentional. It prevents weak matches from being passed into a
future answer generator as if they were evidence.

Source citations

Every RetrievedChunk exposes a citation built from vector metadata:

document ID
rank
score
source project
source system
source entity
source record ID
event timestamp
schema version
chunk hash

The citation key format is:

{source_project}.{source_entity}:{source_record_id}#{chunk_hash_prefix}

Example:

project1.events_sample:evt_sample_001#498f2e7bda2d

This gives the grounded answer layer a compact citation while preserving full
lineage in metadata.

Retrieval trace

Every response contains a RetrievalTrace with:

trace ID
query embedding provider
query embedding model
query embedding model version
embedding dimension
vector backend
collection name
requested top-k
filters
min score
started timestamp
completed timestamp
embedding latency in milliseconds
vector search latency in milliseconds
total retrieval latency in milliseconds

This trace is the debugging spine for replaying why evidence was returned.

Future persistence should write this trace to the metadata store tables created
earlier for retrieval query logs and retrieval result logs.

Response states

The retrieval response supports:

success
empty
failed

Currently implemented behavior:

success: at least one usable chunk was returned.
empty: no usable chunks were returned.
failed: reserved for future error-handling paths.

The engine currently lets unexpected exceptions propagate. A later API layer can
translate those exceptions into structured failure responses and HTTP status
codes.

Local-first behavior

The current implementation uses:

deterministic local embeddings
local NumPy vector store
local generated vector index artifacts
local pytest validation

No paid provider is required for tests.

This is deliberate. Project 5 must remain runnable without cloud credentials,
API keys, or vendor services.

Validation

The retrieval engine is validated in:

tests/test_retrieval_engine.py

The tests cover:

request validation
chunk validation
citation generation
response evidence semantics
trace serialization
query embedding and ranked retrieval
metadata filtering
minimum score filtering
empty result behavior
skipping vector results that have no text

Current validated command set:

python -m pytest tests/test_retrieval_engine.py -q
python -m pytest -q
python -m ruff check .
How this fits Projects 1-5

Project 5 exists to retrieve evidence across Projects 1-4 before any answer is
generated.

The current local sample index contains Project 1 streaming event chunks. The
retrieval engine can already retrieve those chunks by semantic query and filter
them by metadata.

As more sources from Projects 2, 3, and 4 are indexed, the same retrieval engine
will work without changing the answer layer contract.

That is the point of this checkpoint: it creates a reusable evidence layer, not
a chatbot shortcut.

## Metadata filtering

Metadata filtering is now part of the retrieval layer. It constrains semantic
search before answer formatting or LLM generation. This keeps retrieval
grounded by source, domain, event time, schema version, and governance metadata
instead of relying on nearest-neighbor similarity alone.

Vector similarity can retrieve semantically related but operationally wrong
context. A query about Project 4 anomaly output should not drift into Project 1
event features or Project 2/3 marketing marts unless the caller explicitly
allows that. Filters turn retrieval from a foggy lantern into bounded evidence
search.

### Implemented filter fields

| Filter | Metadata field | Purpose |
| --- | --- | --- |
| source_project | source_project | Restrict retrieval to Project 1, Project 2/3, or Project 4 evidence. |
| source_system | source_system | Restrict retrieval to a concrete source system such as local_file or a future database/service adapter. |
| source_table | source_entity | Restrict retrieval to a source table/entity. The CLI uses source_table; stored metadata uses source_entity. |
| domain_tag | domain_tag | Restrict retrieval to one or more business or technical domains. |
| event_timestamp_start | event_timestamp | Inclusive lower bound for event-time filtering. |
| event_timestamp_end | event_timestamp | Inclusive upper bound for event-time filtering. |
| schema_version | schema_version | Restrict retrieval to a specific source or feature schema version. |
| security_classification | security_classification | Local-first governance placeholder for future authorization controls. |

Supported security classification placeholders:

- public
- internal
- confidential
- restricted

The security classification field is currently a metadata constraint only. It is
not yet a role-aware authorization system. API-level access control is planned
for a later checkpoint.

### Retrieval-layer behavior

RetrievalMetadataFilters is the typed filter contract. It validates filter input
and converts it into vector-store filter conditions.

The retrieval engine now supports both generic equality filters and typed
metadata filters.

Generic equality filter example:

    RetrievalRequest(
        query="show Project 1 streaming events",
        filters={"source_project": "project1"},
    )

Typed metadata filter example:

    RetrievalRequest(
        query="show Project 4 anomaly alerts",
        metadata_filters=RetrievalMetadataFilters(
            source_project="project4",
            source_entity="anomaly_predictions",
            domain_tags=("ml_anomalies",),
            event_timestamp_start=...,
            event_timestamp_end=...,
            schema_version="feature_schema_v001",
            security_classification="internal",
        ),
    )

Generic filters are converted into equality conditions. Typed metadata filters
can produce equality, membership, and timestamp range conditions.

### Local vector-store enforcement

The local NumPy vector store enforces the operators needed by this checkpoint:

- EQ
- IN
- GTE
- LTE

This means Project 5 can run metadata-filtered retrieval locally without
Pinecone, Chroma, Milvus, OpenAI, hosted LLMs, or paid APIs.

### CLI usage

The local search CLI supports both generic filters and typed metadata flags.

Generic equality filter example:

    python scripts/search_vector_index.py \
      --index-dir data/generated/vector_index \
      --query "anomaly alerts" \
      --top-k 5 \
      --filter source_project=project1

Typed metadata filter example:

    python scripts/search_vector_index.py \
      --index-dir data/generated/vector_index \
      --query "anomaly alerts" \
      --top-k 5 \
      --source-project project1 \
      --source-system local_file \
      --source-table events_sample \
      --domain-tag streaming_events \
      --event-timestamp-start 2026-06-17T08:00:00+00:00 \
      --event-timestamp-end 2026-06-17T09:00:00+00:00 \
      --schema-version source_schema_v001 \
      --security-classification internal

### Implemented versus planned

Implemented:

- typed metadata filter model
- retrieval engine integration
- local NumPy backend enforcement for metadata filters
- typed metadata flags in the local search CLI
- validation tests for filter construction
- retrieval integration tests
- local vector-store filter tests
- CLI typed-filter smoke tests

Planned:

- API-level metadata filter request schema
- persisted retrieval query logs with filter details
- metrics for filtered retrieval count, empty filtered retrieval count, and low-score filtered results
- role-aware authorization using security_classification
- richer Project 2/3 and Project 4 sample artifacts for stronger filter demos

## Hybrid keyword + vector retrieval

The local retrieval layer now supports three search modes in `scripts/search_vector_index.py`:

- `vector`: dense semantic search over deterministic local embeddings.
- `keyword`: local BM25-style sparse search over indexed chunk text.
- `hybrid`: vector search and keyword search executed over the same local snapshot, then merged with reciprocal-rank fusion.

Hybrid retrieval exists because vector search and keyword search solve different failure modes:

- Vector search catches semantic similarity when the query wording differs from the indexed text.
- Keyword search catches exact source record IDs, model versions, SKU IDs, table/entity names, and rare operational terms.
- Hybrid fusion gives a document more weight when both retrieval channels agree.

The retrieval implementation is local-first and does not require Elasticsearch, OpenSearch, Postgres full-text search, OpenAI, Pinecone, Chroma, FAISS, or a live LLM. The optional Ollama path is only used when `/answer` is called with `llm_provider="ollama"` and is not required for CI.

It uses the existing local vector index snapshot files:

    data/generated/vector_index/vectors.npy
    data/generated/vector_index/documents.jsonl
    data/generated/vector_index/manifest.json

The keyword index is built from the readable chunk text already preserved in `documents.jsonl`. The vector path uses the existing deterministic query embedding and local NumPy vector store.

Hybrid results expose traceable scoring fields:

    fused_score
    matched_channels
    vector_score
    keyword_score
    vector_rank
    keyword_rank
    score_details

This keeps retrieval explainable. A result can be traced back to whether it came from dense vector search, sparse keyword search, or both.

Example local keyword search:

    python scripts/search_vector_index.py \
      --index-dir data/generated/vector_index \
      --query "evt_sample_001 product_view sku_001" \
      --top-k 5 \
      --mode keyword

Example local hybrid search:

    python scripts/search_vector_index.py \
      --index-dir data/generated/vector_index \
      --query "model version v002 anomaly rollback" \
      --top-k 5 \
      --mode hybrid

Metadata filters work across all modes:

    python scripts/search_vector_index.py \
      --index-dir data/generated/vector_index \
      --query "model version v002 anomaly rollback" \
      --top-k 5 \
      --mode hybrid \
      --source-project project4

Current local limitation: the generated sample index is intentionally tiny. If it only contains Project 1 sample chunks, a Project 4 query cannot retrieve real Project 4 evidence unless Project 4 documents have been extracted, chunked, embedded, and indexed.

In that case, `--source-project project4` correctly returns zero results rather than inventing evidence.

This is still retrieval-only. No answer generation and no LLM call happen in this layer.

## Query Router and Controlled Tool Boundaries

Project 5 uses a deterministic query router to select one approved decision-intelligence path before any execution layer runs. This is deliberately not an open-ended agent. The router can select only these controlled routes:

- `sql_query` for structured warehouse-style analytics questions.
- `vector_search` for semantic retrieval fallback.
- `anomaly_search` for Project 4 anomaly/model-output questions.
- `metric_summary` for observability, latency, freshness, and platform metric questions.

The router returns a `QueryRouteDecision` containing the original query, selected route, selected tool name, confidence, reason, filters, and a route trace. The trace records every evaluated rule and whether it matched, so a future audit log can replay why a query was sent to a given path.

Current local implementation:

- `project5_ai.routing.models` defines the route contract.
- `project5_ai.routing.router.classify_query()` performs deterministic rule-based classification.
- `project5_ai.tools.*` defines safe tool boundaries for SQL, vector search, anomaly search, and metric summaries.
- Tool stubs currently return `not_executed` payloads with route traces and backend requirements.

Current non-implemented boundaries:

- SQL execution is not implemented yet.
- Vector retrieval execution through the router is not implemented yet.
- Project 4 anomaly lookup is not implemented yet.
- Metrics backend lookup is not implemented yet.
- No LLM is involved in routing.

This keeps the platform aligned with the retrieval-first architecture: route selection happens before retrieval or structured execution, and answer generation must still use retrieved or tool-returned evidence only.
### Heuristic reranking

Project 5 supports deterministic local reranking after vector, keyword, or hybrid retrieval. Reranking is a post-retrieval step only: it does not replace metadata filtering, hybrid fusion, source lineage, or the rule-based query router.

The local reranker scores each retrieved candidate using these components:

- original retrieval similarity or fused retrieval score
- keyword overlap between the user query and candidate text
- metadata freshness from event or ingestion timestamps
- controlled route alignment from the query router
- source-project priority

The CLI exposes this path with the `--rerank` flag:

    python scripts/search_vector_index.py \
      --index-dir data/generated/vector_index \
      --query "revenue anomaly caused by campaign change" \
      --top-k 5 \
      --mode hybrid \
      --rerank

When reranking is enabled, each JSON result includes the original retrieval score, rerank score, rerank rank, inferred route, and an explanation object. The explanation records the similarity, keyword-overlap, freshness, route-match, source-priority, matched-keyword, and weight components used to produce the final score.

Route matching intentionally uses only route-relevant metadata fields such as source project, source entity, source record ID, domain tag, pipeline run ID, and security classification. Generic embedding metadata is ignored for route matching so that fields like `embedding_model` do not accidentally make every chunk appear related to model or anomaly queries.

Cross-encoder reranking is still optional and not implemented. If added later, it should sit behind a provider abstraction, remain disabled for local tests, and preserve the same explanation and lineage contract.

### API observability status

Current implementation includes a Prometheus `/metrics` endpoint backed by `prometheus-client`. The API exposes process-local counters, histograms, and gauges from an explicit API metrics collector. `/retrieve` records request count, latency, empty retrieval, and retrieval-error outcomes. `/answer` records answer request count, generation latency, insufficient evidence, selected provider, retrieval failure, generation failure, and LLM provider failure for generation errors. Prometheus scrape configuration and Grafana dashboards are implemented for local observability. A deterministic local alerting layer is also implemented for typed alert events, JSONL/in-memory writers, default rules, and local rule evaluation. Prometheus alert rule files, Alertmanager, PostgreSQL alert persistence, API alert history, and Slack/email/webhook delivery remain planned work.

### Grounded answer validation

The answer layer now includes a deterministic post-generation validator. Prompt instructions alone are not treated as proof of grounding. After the provider returns output, the service validates that the answer cites retrieved evidence labels and contains at least one stable marker from the retrieved evidence.

The validator is intentionally conservative. It can reject missing citations, unknown citations, and cited answers that do not reference retrieved evidence markers. It does not perform semantic entailment or full hallucination detection. Those belong to later RAG evaluation and answer-quality checkpoints.

### Answer audit logging

The `/answer` API now emits structured audit events at the API boundary. The audit path is intentionally separate from answer generation: response construction remains unchanged, and the audit payload is built from already-produced response or failure metadata.

The success event is `answer.completed`. Failure events use `answer.failed` with either retrieval failure or answer-generation failure details. Audit payloads preserve replay fields such as request ID, trace ID, query, provider/model metadata, prompt version, citations, evidence document IDs, usage counters, latency, and grounding validation summary.

The audit logger intentionally does not log answer text, retrieved evidence text, prompt text, or full result payloads. This keeps logs useful for replay and debugging without leaking bulky context or generated content.

Current limitation: audit events are emitted to structured logs only. Durable PostgreSQL persistence for answer audit events remains planned.

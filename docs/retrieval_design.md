# Retrieval Engine Design

## Current local implementation

AI-Decision-Intelligence-Layer implements a local evidence-retrieval layer over generated RAG chunks.

Implemented locally:

* retrieval request and response contracts;
* deterministic query embedding through the provider abstraction;
* local NumPy vector-store search;
* top-k retrieval and minimum-score filtering;
* source citations, metadata, and retrieval trace IDs;
* embedding, vector-search, and total-retrieval latency tracking;
* empty-evidence responses when no usable context exists;
* `GET /health` and `GET /index/status`;
* `POST /documents/search` for retrieved evidence chunks;
* `POST /retrieve` for no-LLM retrieval evidence;
* `POST /answer` for retrieval-first grounded answers;
* local CLI-backed search integration for API execution;
* metadata-filtered retrieval;
* vector, keyword, and hybrid retrieval;
* deterministic heuristic reranking;
* mock-provider answer tests and optional local Ollama answer execution;
* HTTP 503 mapping for local retrieval execution failures.

The current local API retrieval path uses a CLI adapter over the local vector-index
snapshot. The API does not claim a direct in-process retrieval-service
implementation.

## Retrieval-first behavior

Retrieval is the evidence layer. The optional answer layer is not a database and
does not answer from model memory.

```text
natural-language query
        ↓
retrieval request
        ↓
query embedding and local search mode
        ↓
metadata and score filtering
        ↓
retrieved chunks, citations, and trace metadata
        ↓
POST /retrieve returns evidence only
        ↓
POST /answer uses the selected provider only after usable evidence exists
```

`POST /retrieve` never generates natural-language answer text and never calls an
LLM.

`POST /answer` retrieves evidence first, builds its prompt from retrieved
evidence, and invokes the selected provider only when usable evidence is
available. Empty retrieval returns insufficient evidence and does not call the
provider.

The validated default path uses deterministic local embeddings, a local NumPy
vector store, local generated index artifacts, and the mock answer provider.
The deterministic embedding provider validates retrieval plumbing and repeatable
tests; it is not presented as a production semantic embedding model.

## Retrieval trace and citations

With `debug: true`, an API search or answer response includes `debug_trace`:
`request_id`, `trace_id`, `route`, `search_mode`, `reranked`, `latency_ms` and
`details` (`implementation`, `filters`, `top_k`, `result_count`, and for
`/answer` the `relevance_gate` counts). Without `debug`, `debug_trace` is null.
The in-process retrieval engine (`project5_ai.retrieval.engine`, used by tests,
not by the API) keeps a richer trace of its own.

Each retrieved chunk exposes a citation built from source metadata and chunk
lineage. Citation details preserve document identity, rank, score, source
project, source system, source entity, source record ID, event timestamp,
schema version, and chunk hash.

The API response `status` is `ok` when results are returned, `empty` when none
remain after retrieval and filtering, and `error` in an error body. (`success`,
`empty` and `failed` are the states of the in-process engine only.)

## Current local boundaries

The local implementation does not include:

* query caching;
* PostgreSQL persistence for retrieval logs;
* authentication or authorization;
* a direct in-process API retrieval service replacing the CLI adapter;
* external vector databases or paid retrieval providers.

## Known limits

- **Registry questions.** A question whose words are in every registry record, such as "Which model version is active in production?", is not guaranteed to rank the active record first, because no word of the question separates it. With more than five versions it can fall out of the five kept results.
- **Near-duplicates.** Records of one entity type share one template, so for a question about a type they fill the five kept results by design. Results with equal fused scores are ordered by document id.
- **Words the records do not use.** A question word found in no record is tried in its base form (flagged meets flag, anomalous meets anomaly), then in its other forms (spent meets spend, engaged meets engagement), and a filler word that no record holds (use, more, involved) is dropped, so questions such as INF-ON6 ("Which users had anomalous predictions?") and INF-ON8 ("Which feature schemas do the models use?") are answered. A question that keeps a word found in no record together with only common index words is still refused by the relevance gate: the gate cannot tell it from an off-topic question dressed in index words.
- **The gate depends on the index.** Coverage weighs words by how many documents hold them, so the same question and record can score differently on another index.
- **Embeddings.** The deterministic 64-bucket hash embedding tests the retrieval path; it is weak at meaning, and hybrid search leans on the keyword side.
- **Data trust.** A record is indexed as its source wrote it. A forged record in an upstream source is indexed as true.
- **Injected text.** Evidence is delimited in the prompt, but delimiting cannot stop a real model from obeying text written inside a record or a question.
- **Repeatability.** With a real model, answers to the same question are not perfectly repeatable; the mock provider is.
- **User records.** A user-feature document shows that user's activity counts, spend and timestamps to anyone who can query the index.

## Metadata filtering

Metadata filtering constrains retrieval before answer formatting or provider
invocation. It keeps retrieval bounded by source, domain, time, schema, and
governance metadata rather than nearest-neighbor similarity alone.

### Implemented filter fields

| Filter                    | Metadata field            | Purpose                                                          |
| ------------------------- | ------------------------- | ---------------------------------------------------------------- |
| `source_project`          | `source_project`          | Restrict retrieval to a source project.                          |
| `source_system`           | `source_system`           | Restrict retrieval to a concrete source system.                  |
| `source_table`            | `source_entity`           | Restrict retrieval to a source table or entity.                  |
| `domain_tag`              | `domain_tag`              | Restrict retrieval to one or more technical or business domains. |
| `event_timestamp_start`   | `event_timestamp`         | Inclusive event-time lower bound.                                |
| `event_timestamp_end`     | `event_timestamp`         | Inclusive event-time upper bound.                                |
| `schema_version`          | `schema_version`          | Restrict retrieval to a schema version.                          |
| `security_classification` | `security_classification` | Apply a local metadata constraint.                               |

The two time bounds are compared with `event_timestamp` as instants, not as text: a bound must carry a timezone offset, any offset gives the same result for the same instant, and a record whose `event_timestamp` is missing, not ISO-8601 or without an offset does not match.

Supported local security-classification values are:

```text
public
internal
confidential
restricted
```

`security_classification` is a metadata filter only. It is not authentication,
authorization, RBAC, or role-aware access control.

### Filter behavior

`RetrievalMetadataFilters` is the typed filtering contract. It validates filter
input and converts it into local vector-store conditions.

The retrieval path supports generic equality filters and typed metadata filters.
Typed filters support equality, membership, and timestamp-range conditions.

The local NumPy vector store enforces:

```text
EQ
IN
GTE
LTE
```

The API and local search path expose their supported metadata-filter fields.
When the local index has no evidence matching a filter, retrieval returns an
empty result rather than inventing evidence.

For example, filtering to `source_project=project4` correctly returns zero
results when ML-Pipeline-Anomaly-Detection artifacts are not present in the local index snapshot.

### Local CLI usage

Generic equality-filter example:

```bash
python scripts/search_vector_index.py \
  --index-dir data/generated/vector_index \
  --query "anomaly alerts" \
  --top-k 5 \
  --filter source_project=project1
```

Typed metadata-filter example:

```bash
python scripts/search_vector_index.py \
  --index-dir data/generated/vector_index \
  --query "streaming events" \
  --top-k 5 \
  --source-project project1 \
  --source-system local_file \
  --source-table events_sample \
  --domain-tag streaming_events \
  --event-timestamp-start 2026-06-17T08:00:00+00:00 \
  --event-timestamp-end 2026-06-17T09:00:00+00:00 \
  --schema-version source_schema_v001 \
  --security-classification internal
```

Filtering remains retrieval-only. It does not execute router tools, generate an
answer, or call an LLM.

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
    data/generated/vector_index/term_statistics.json (written by the index build; absent in an older index)
    data/generated/vector_index/manifest.json

The keyword index is built from the readable chunk text already preserved in `documents.jsonl`. The vector path uses the existing deterministic query embedding and local NumPy vector store.

Keyword search folds plurals the way the coverage rule does, so `products` meets `product`. Identifiers such as `isolation_forest:v004` and words ending in -ss, -us, -is or -as are not changed.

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

Current local limitation: the generated sample index is intentionally tiny. If it only contains Real-time-personalization-pipeline sample chunks, an ML-Pipeline-Anomaly-Detection query cannot retrieve real ML-Pipeline-Anomaly-Detection evidence unless ML-Pipeline-Anomaly-Detection documents have been extracted, chunked, embedded, and indexed.

In that case, `--source-project project4` correctly returns zero results rather than inventing evidence.

This is still retrieval-only. No answer generation and no LLM call happen in this layer.

## Query Router and Controlled Tool Boundaries

This repository uses a deterministic query router to classify a request into one
approved decision-intelligence path. It is not an open-ended agent and does not
execute arbitrary tools.

The router can select only these controlled routes:

* `sql_query` for structured warehouse-style analytics questions.
* `vector_search` for semantic retrieval questions.
* `anomaly_search` for ML-Pipeline-Anomaly-Detection anomaly or model-output questions.
* `metric_summary` for observability, latency, freshness, and platform-metric questions.

The router returns a `QueryRouteDecision` containing the original query, selected
route, selected tool name, confidence, reason, filters, and route trace. The
trace records the evaluated rules and their outcomes so an operator can inspect
why the request was classified into a particular route.

Current local implementation:

* `project5_ai.routing.models` defines the route contract.
* `project5_ai.routing.router.classify_query()` performs deterministic rule-based classification.
* `project5_ai.tools.*` defines controlled SQL, vector, anomaly, and metric tool boundaries.
* Tool stubs return `not_executed` payloads with route traces and backend requirements.
* `POST /documents/search` and `POST /retrieve` provide the implemented direct local retrieval execution paths.
* `POST /answer` retrieves evidence first and invokes the selected provider only after usable evidence is available.

Current local boundaries:

* The router itself does not invoke the retrieval service.
* SQL execution is not implemented.
* ML-Pipeline-Anomaly-Detection anomaly backend lookup is not implemented.
* Metrics backend lookup is not implemented.
* No LLM participates in query routing.

This preserves the retrieval-first architecture: route selection is controlled,
retrieval remains the evidence layer, and answer generation can use only
retrieved or tool-returned evidence.

### Heuristic reranking

This repository supports deterministic local reranking after vector, keyword, or
hybrid retrieval. Reranking is a post-retrieval step only. It does not replace
metadata filtering, hybrid fusion, source lineage, or controlled routing.

The local reranker scores each candidate from its retrieval score relative to
the best candidate, its keyword overlap with the question, and whether it fits
the route of the question. Freshness and source priority exist as parts of the
formula but weigh 0 by default, so the score uses neither the clock nor a fixed
order of sources.

The CLI exposes reranking through `--rerank`:

```bash
python scripts/search_vector_index.py \
  --index-dir data/generated/vector_index \
  --query "revenue anomaly caused by campaign change" \
  --top-k 5 \
  --mode hybrid \
  --rerank
```

When reranking is enabled, each result includes the original retrieval score,
rerank score, rerank rank, inferred route, and explanation metadata. The
explanation records similarity, keyword overlap, freshness, route match,
source priority, matched keywords, and weighting components. Freshness and
source priority are recorded as 0 unless a configuration gives them a weight.

Route matching uses route-relevant metadata such as source project, source
entity, source record ID, domain tag, pipeline run ID, and security
classification. Generic embedding metadata is excluded from route matching.

Cross-encoder reranking is not part of the local implementation. The implemented
reranker is deterministic, heuristic, and explainable.

### API observability status

The API exposes Prometheus text metrics at `GET /metrics` through an explicit
process-local metrics collector.

`POST /retrieve` records request count, latency, empty-retrieval outcomes, and
retrieval-error outcomes. `POST /answer` records answer request count,
generation latency, insufficient-evidence outcomes, selected provider,
retrieval failures, generation failures, and provider failures.

Local Prometheus scrape configuration, Grafana datasource and dashboard
provisioning, and deterministic local alert evaluation are implemented.

Current local boundaries:

* No Prometheus alert-rule files.
* No Alertmanager configuration.
* No PostgreSQL alert-event persistence.
* No API alert-history endpoint.
* No Slack, email, or webhook delivery.

### Grounded answer validation

The answer layer includes a deterministic post-generation validator. Prompt
instructions alone are not treated as proof of grounding.

After the provider returns output, the service validates that the answer cites
retrieved evidence labels and contains at least one stable marker from the
retrieved evidence.

The validator can reject missing citations, unknown citations, and cited answers
that do not reference retrieved evidence markers. It does not perform semantic
entailment or full hallucination detection. Those checks are outside the current
deterministic validation scope.

### Answer audit logging

The `/answer` API emits structured audit events at the API boundary. The audit
path is separate from answer generation, and response construction remains
unchanged.

Successful responses emit `answer.completed`. Failure events emit
`answer.failed` with retrieval-failure or answer-generation-failure details.

Audit payloads preserve replay metadata including request ID, trace ID, query,
provider and model metadata, prompt version, citations, evidence document IDs,
usage counters, latency, and grounding-validation summary.

The audit logger excludes answer text, retrieved evidence text, prompt text, and
full result payloads.

Audit events are emitted to structured logs only. Durable PostgreSQL persistence
for answer audit events is not implemented.

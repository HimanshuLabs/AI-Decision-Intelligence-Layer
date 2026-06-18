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

Not implemented in this checkpoint:

- FastAPI retrieval endpoint.
- No-LLM answer formatter.
- LLM prompt generation.
- Hybrid SQL or keyword retrieval.
- Reranking.
- Query cache.
- PostgreSQL persistence for retrieval logs.
- Authentication or authorization.

## Design principle

Retrieval is the evidence layer. The LLM, when added later, must not be treated
as a database and must not answer from memory. The runtime sequence is:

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
future no-LLM or LLM answer layer

If retrieval returns no usable chunks, the downstream answer layer must treat the
request as insufficient evidence.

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

This gives the future answer layer a compact citation while preserving full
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

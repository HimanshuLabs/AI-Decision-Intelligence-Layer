# Embedding and Indexing

Project 5 uses embeddings as the bridge between validated RAG chunks and future vector retrieval.

This layer is local-first by default. The current implementation does not require an API key, paid SDK, model download, cloud account, or network call.

## Implemented

The repository currently supports deterministic local chunk embeddings.

Implemented files:

- `src/project5_ai/embeddings/base.py`
- `src/project5_ai/embeddings/models.py`
- `src/project5_ai/embeddings/registry.py`
- `src/project5_ai/embeddings/deterministic.py`
- `scripts/embed_chunks.py`
- `tests/test_deterministic_embeddings.py`

Implemented flow:

```text
validated RAG documents
        ↓
word-overlap chunks
        ↓
deterministic local embedding provider
        ↓
local embeddings JSONL artifact
        ↓
future vector index
```

The deterministic provider is intended for:

- CI validation
- local demos
- retrieval pipeline plumbing
- no-paid-key development
- repeatable tests
- embedding artifact shape validation

It is not a production semantic embedding model.

## Deterministic provider

Provider name:

```text
deterministic
```

Model name:

```text
deterministic-hash-embedding
```

Model version:

```text
local-v001
```

Default dimension:

```text
64
```

The provider uses stable feature hashing over normalized text features. It does not use Python's randomized built-in hash function. The same input text, model version, and dimension produce the same vector across runs.

The vector is L2-normalized and validated by `EmbeddingResult`.

## Why this exists

A production RAG platform needs provider abstraction before real model integration.

This project must be able to validate the pipeline without OpenAI, Hugging Face, Pinecone, Chroma, FAISS, Milvus, or any paid/cloud service.

The deterministic provider gives us a cheap, repeatable baseline so the rest of the platform can be built and tested first:

```text
chunk validation
embedding generation
embedding metadata
future vector indexing
future retrieval evaluation
future no-LLM fallback
```

Real semantic embeddings can be added later behind the same `EmbeddingProvider` interface.

## Input artifact

The embedding script reads chunk JSONL records from:

```text
data/generated/chunks.jsonl
```

Each chunk record is expected to contain:

- `chunk_id`
- `chunk_hash`
- `text`
- `metadata`
- `word_count`

The chunk metadata should already contain source lineage such as:

- source project
- source system
- source entity
- source record ID
- event timestamp
- ingestion timestamp
- schema version
- pipeline run ID
- domain tag
- parent document ID
- parent document hash
- source document hash

## Output artifact

The embedding script writes:

```text
data/generated/embeddings.jsonl
```

Each output record contains:

- `input_id`
- `vector`
- `dimension`
- `provider_name`
- `model_name`
- `model_version`
- `text_hash`
- `created_at`
- `metadata`

The metadata is enriched with:

- `chunk_hash`
- `word_count`
- `embedding_provider`
- `embedding_model`
- `embedding_model_version`
- `embedding_dimension`
- `embedding_algorithm`

Generated embedding artifacts are local runtime outputs and should not be committed.

## Run locally

From the repo root:

```bash
source .venv/bin/activate

python scripts/embed_chunks.py \
  --input data/generated/chunks.jsonl \
  --output data/generated/embeddings.jsonl \
  --provider deterministic
```

Expected output shape:

```text
embedded_chunks=2 provider=deterministic model=deterministic-hash-embedding version=local-v001 dimension=64 output=data/generated/embeddings.jsonl
```

Inspect the artifact:

```bash
test -s data/generated/embeddings.jsonl
wc -l data/generated/embeddings.jsonl
head -2 data/generated/embeddings.jsonl
```

## Validation

Focused validation:

```bash
python -m pytest tests/test_deterministic_embeddings.py -q
```

Full validation:

```bash
python -m pytest -q
python -m ruff check .
```

## Current boundary

Implemented:

- provider-neutral embedding interface
- embedding request/result validation
- deterministic local provider
- deterministic batch behavior through the base provider contract
- chunk-to-embedding JSONL script
- local embedding artifact generation
- metadata and lineage preservation in embedding output

Not implemented yet:

- persistent vector index
- vector similarity search
- metadata-filtered retrieval
- retrieval API
- retrieval evaluation harness
- no-LLM answer fallback
- optional LLM answer generation

## Future indexing design

The next layer should take `embeddings.jsonl` and build a local vector index.

Expected index responsibilities:

- load embedding vectors
- validate vector dimension
- validate finite numeric values
- preserve chunk metadata
- support top-k similarity search
- expose scores
- expose source lineage
- support metadata filters
- return insufficient evidence when no relevant context exists

The first local vector store should remain free and local. A simple in-process index is acceptable before adding FAISS, Chroma, Milvus, Pinecone, or any managed provider.

## Production notes

The deterministic provider is useful for pipeline correctness, not semantic quality.

For production semantic retrieval, a real embedding model should be added later as another `EmbeddingProvider` implementation. Tests must still pass without that provider. Paid or cloud-backed providers must remain optional and config-driven.

Retrieval remains the source of truth. The LLM, when added, must only reason over retrieved context and must not become the database.

# Embedding and Local Indexing

AI-Decision-Intelligence-Layer converts validated RAG chunks into deterministic local embedding
artifacts and a local NumPy vector-index snapshot.

The default path is local-first and reproducible. It does not require an API
key, model download, cloud account, paid SDK, or network call for the pipeline,
tests, or CI path.

## Current implementation

The implemented local artifact flow is:

```text
data/generated/documents_validated.jsonl
        ↓
scripts/chunk_documents.py
        ↓
data/generated/chunks.jsonl
        ↓
scripts/incremental_index.py
        ↓
data/generated/vector_index/
data/generated/state/watermarks.json
```

The local vector-index snapshot is used by the evidence-search, retrieval, and
grounded-answer paths after retrieval selects usable context.

## Deterministic embedding provider

The default embedding provider is deterministic and repeatable.

| Field             | Value                          |
| ----------------- | ------------------------------ |
| Provider          | `deterministic`                |
| Model             | `deterministic-hash-embedding` |
| Model version     | `local-v001`                   |
| Default dimension | `64`                           |

The provider uses stable feature hashing over normalized text features. It does
not use Python's randomized built-in hash function. The same input text, model
version, and dimension produce the same vector across runs.

Embedding results are validated for non-empty finite vectors, expected
dimension, provider identity, model identity, and model version. Vectors are
L2-normalized before they become local index input.

The deterministic provider validates pipeline mechanics and retrieval plumbing.
It is not presented as a production semantic embedding model.

## Chunk and embedding artifacts

`data/generated/chunks.jsonl` contains retrieval-ready chunks with stable chunk
identity, chunk hash, text, word count, and lineage metadata.

Chunk metadata preserves:

```text
source_project
source_system
source_entity
source_record_id
event_timestamp
ingestion_timestamp
schema_version
pipeline_run_id
domain_tag
parent_document_id
parent_document_hash
source_document_hash
security_classification
```

The pipeline has no separate embedding stage. The index stage plans from
`chunks.jsonl` and embeds only the chunks that are new or changed.

`scripts/embed_chunks.py` is a standalone tool and is not run by the pipeline.
When run by hand, it writes embedding records to:

```text
data/generated/embeddings.jsonl
```

Each embedding record includes:

```text
input_id
vector
dimension
provider_name
model_name
model_version
text_hash
created_at
metadata
```

Embedding metadata preserves the chunk hash, word count, embedding provider,
embedding model, embedding-model version, embedding dimension, and embedding
algorithm.

Files under `data/generated/` are local runtime artifacts and remain ignored by
Git.

## Local vector-index snapshot

`scripts/incremental_index.py` maintains the local NumPy vector-index snapshot:

```text
data/generated/vector_index/vectors.npy
data/generated/vector_index/documents.jsonl
data/generated/vector_index/term_statistics.json
data/generated/vector_index/manifest.json
```

The snapshot contains vectors and document records required for local vector,
keyword, hybrid, metadata-filtered, and reranked retrieval.

The manifest records collection identity, index version, dimension, input hash,
source input path, vector count, upsert count, skipped count, deleted count, and
update time. It also records the embedding provider, model, and model version,
which the search script uses to embed the query.

The manifest also records `source_reads`: for each source, by `source_id`,
`records_read`, `slice_limit` (null for a source read in full) and `truncated`
(true when the source held more records than were read). A reader of the
manifest can therefore see, for example, 1,000 records of at most 1,000,
truncated true. The ML-Pipeline-Anomaly-Detection predictions source, which is read from one batch
run, also records `batch_run_id` (null when the anomaly platform held no batch run) and
`selection_row_count`, the anomalies of that run before the slice limit. The
index stage takes these from the extraction summary of the
same run (`--source-summary`) and refuses a summary that does not describe its
chunks. Entries of sources that a run does not contain are kept from the
previous manifest. A source whose entry carries `batch_run_id` is replaced by
its read: after the run the index must hold exactly that source's documents of
the input (entries removed by `--delete-missing` in the same run count as
removed). A run that would keep any other document of that source, for example
one from an earlier batch run or from an index built before batch runs were
read, is refused before anything is written, with "Nothing was changed"; build
a fresh index in a new directory instead (see the operations runbook). `source_reads` is manifest data: no data file holds it, so
it is under no hash, and it does not change the eight-file signature rule. An
index written before `source_reads` existed has none; the read of its sources
is then not known, and nothing reports it as not truncated.

The validated local collection is:

```text
project5_local
```

The validated index version is:

```text
local-index-v001
```

## Incremental indexing and watermarks

Incremental state is stored in:

```text
data/generated/state/watermarks.json
```

The state tracks source high-watermarks and stable indexed-document state.
High-watermark keys use:

```text
source_project.source_system.source_entity
```

Example:

```text
project1.local_file.events_sample
```

A record is selected for upsert when it is new or when index-relevant stable
content changes, including text or content hash, chunk hash, source-document
hash, embedding model, embedding-model version, or index version.

Records that persisted state proves are unchanged are skipped. Late or
reprocessed records do not move a source high-watermark backward.

Nothing is removed from the index by default. With `--delete-missing`, a run
removes entries that are absent from its input, but only for sources that the
input contains, and never more than `--max-delete-fraction` of them. A run with
a different `--dimension` than the existing index is refused before any write.

Index files are staged and then renamed into place, and the manifest records the
SHA-256 of `vectors.npy`, `documents.jsonl` and `term_statistics.json`. Readers
verify those hashes and refuse an index that does not match. Only one writer can
run at a time.

`term_statistics.json` holds how many documents of the snapshot have a text and
in how many of them each term occurs. The writer counts them from the documents
it writes, on every write, so they always equal a fresh count over the documents
that remain after an upsert or a delete. The search reads them to compute
`query_term_coverage` instead of counting every document on every search. The
file is deterministic: the same documents give the same bytes. An index written
before this file existed has none and its manifest names none. Such an index is
complete: the search counts the terms itself, as it did before, and gives the
same values. It gains the file the next time the index is written.

## Local execution

Run the complete deterministic sample pipeline:

```bash
python scripts/run_local_pipeline.py \
  --repo-root . \
  --mode sample \
  --pretty
```

Run the standalone embedding tool (not part of the pipeline):

```bash
python scripts/embed_chunks.py \
  --input data/generated/chunks.jsonl \
  --output data/generated/embeddings.jsonl \
  --provider deterministic
```

Run incremental index maintenance directly:

```bash
python scripts/incremental_index.py \
  --chunks data/generated/chunks.jsonl \
  --index-dir data/generated/vector_index \
  --state-dir data/generated/state
```

Inspect generated artifacts, local index state, and watermark state:

```bash
python scripts/check_pipeline_status.py \
  --repo-root . \
  --pretty
```

## Validation

The local embedding and indexing path is validated through deterministic tests,
artifact validation, local pipeline checks, and retrieval behavior.

Run focused checks:

```bash
python -m pytest -q -W error \
  tests/test_deterministic_embeddings.py \
  tests/test_incremental_indexing.py
```

Run repository-wide checks during final validation:

```bash
python -m pytest -q
python -m ruff check .
```

## Boundary

The default embedding and local-index path does not use external vector
databases, paid embedding APIs, or cloud-managed indexing services.

Retrieval remains the evidence layer. The optional answer layer can use only
retrieved context and cannot treat embeddings or an LLM as the source of truth.

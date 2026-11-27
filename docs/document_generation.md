# RAG Document Generation and Validation

AI-Decision-Intelligence-Layer converts local source-extract records into validated RAG documents
before chunking, embedding, indexing, retrieval, or grounded answer generation.

This is a data-engineering control boundary. Retrieval treats indexed chunks as
evidence, so malformed, weakly identified, stale, or lineage-free documents
must be rejected before they become retrieval context.

## Current implementation

The implemented local artifact flow is:

```text
source extract JSONL
        ↓
scripts/generate_documents.py
        ↓
data/generated/documents.jsonl
        ↓
scripts/validate_documents.py
        ↓
data/generated/documents_validated.jsonl
        ↓
scripts/chunk_documents.py
        ↓
embedding, indexing, retrieval, and answer layers
```

The local validation corpus uses deterministic sample extracts. It does not
demonstrate live ingestion from every upstream runtime.

## Document contract

Each generated document is a JSON object with these top-level fields:

```text
content_hash
document_id
generated_at
metadata
status
text
```

The validator requires every top-level field.

`document_id` is deterministic and derived from source identity. `text` is the
retrieval-ready rendered record text. `status` records the document lifecycle
state. `generated_at` is timezone-aware generation metadata.

## Required lineage metadata

Each document preserves metadata needed for traceability, metadata filtering,
replay, and incremental indexing:

```text
domain_tag
embedding_model
embedding_model_version
event_timestamp
ingestion_timestamp
schema_version
source_document_hash
source_entity
source_id
source_project
source_record_id
source_system
```

Optional metadata fields:

```text
pipeline_run_id
extra
```

When supplied, `pipeline_run_id` must be non-empty. When supplied, `extra` must
be an object.

Generated document records use `not_embedded` values for embedding fields.
Downstream chunking and embedding artifacts preserve their actual provider,
model, version, and dimension metadata.

## Hashing and identity

`content_hash` is a lowercase 64-character SHA-256 digest computed from stable
document content:

```text
document_id
text
metadata
status
```

`generated_at` and `content_hash` itself are excluded from the hash input. So are
the per-run metadata fields `ingestion_timestamp` and `pipeline_run_id`: they are
stored in `metadata` but not hashed. A source record that is extracted and
regenerated at a different time keeps the same content hash when its stable
content is unchanged.

The document writer and the document validator compute the hash with the same
function, so text in any language validates.

`chunk_hash` follows the same rule. It covers `chunk_id`, `text`, `word_count`,
and the chunk metadata without `ingestion_timestamp`, `pipeline_run_id`, and the
parent document `generated_at`.

`source_document_hash` is distinct from `content_hash`. It ties the generated
document back to the extracted source record and supports downstream
change-detection and incremental-indexing decisions.

## Validation rules

Document validation rejects:

* missing required top-level fields;
* missing required lineage metadata;
* blank document IDs or text;
* text beyond the configured document-length bound;
* invalid document status;
* invalid or mismatched SHA-256 hashes;
* malformed timestamps;
* timezone-naive timestamps;
* non-object metadata;
* non-object `metadata.extra`;
* blank `metadata.pipeline_run_id` when it is supplied.

`metadata.event_timestamp` may be null when a source record has no event time.
`metadata.ingestion_timestamp` must always be present and timezone-aware.

Validation failure prevents the record from becoming retrieval context.

## Local execution

Run the complete deterministic sample pipeline:

```bash
python scripts/run_local_pipeline.py \
  --repo-root . \
  --mode sample \
  --pretty
```

Run document generation and validation directly when isolating this artifact
boundary:

```bash
python scripts/generate_documents.py \
  --input data/generated/source_extracts.jsonl \
  --output data/generated/documents.jsonl

python scripts/validate_documents.py \
  --input data/generated/documents.jsonl \
  --output data/generated/documents_validated.jsonl
```

Expected validation output includes:

```text
Document validation passed.
Validated documents: <count>
```

Files under `data/generated/` are local runtime artifacts and remain ignored by
Git.

## Boundary

Document generation creates validated, lineage-bearing retrieval input. It does
not retrieve evidence, execute a query-router tool, call an LLM, or generate an
answer.

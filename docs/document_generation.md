# RAG Document Generation and Validation

Project 5 converts extracted source records from Projects 1-4 into generated RAG documents before chunking, embedding, vector indexing, retrieval, or LLM answer generation.

This layer is a data engineering boundary, not a chatbot feature. If documents are malformed, stale, weakly identified, or missing lineage, they must fail before they become retrieval context.

## Implemented status

Implemented locally:

- deterministic document generation from extracted source records
- RagDocument and RagDocumentMetadata models
- deterministic SHA-256 hashing helpers
- generated document payload validation
- JSONL validation CLI
- tests for hashing, validation contracts, payload validation, and CLI behavior

Not implemented yet:

- chunk generation
- embedding providers
- vector store indexing
- retrieval API
- LLM answer generation
- observability metrics for validation failures

## Current flow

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
    chunking later
            ↓
    embedding later
            ↓
    vector indexing later
            ↓
    retrieval later

## Generated document shape

Each generated document is a JSON object with these top-level fields:

    content_hash
    document_id
    generated_at
    metadata
    status
    text

The validator requires all top-level fields to exist.

## Required metadata

Each document must include metadata needed for lineage, governance, filtering, and future replay:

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

Optional metadata currently supported:

    pipeline_run_id
    extra

pipeline_run_id is optional because some locally simulated or early-stage sources may not have an orchestrator run ID yet. When provided, it must be non-empty.

extra is optional. When provided, it must be an object.

## Hashing rules

content_hash is computed from stable document content only:

    document_id
    text
    metadata
    status

The following fields are intentionally excluded from the content hash:

    content_hash
    generated_at

This prevents the hash from changing only because the document was regenerated at a different time.

source_document_hash is a separate hash from the extracted source record. It ties the generated document back to the source extraction layer and supports future incremental indexing decisions.

Both hashes must be lowercase 64-character SHA-256 hex digests.

## Validation rules

The document validator fails on:

- missing required top-level fields
- missing required metadata fields
- empty document_id
- empty text
- text longer than the configured max document length
- invalid document status
- invalid SHA-256 hash format
- mismatched content_hash
- malformed timestamps
- timezone-naive timestamps
- non-object metadata
- non-object metadata.extra
- empty metadata.pipeline_run_id when provided

metadata.event_timestamp may be null for source records where no event time exists. metadata.ingestion_timestamp must always be present and timezone-aware.

## CLI usage

Validate generated documents:

    python scripts/validate_documents.py \
      --input data/generated/documents.jsonl \
      --output data/generated/documents_validated.jsonl

Expected successful output:

    Document validation passed.
    Input: data/generated/documents.jsonl
    Output: data/generated/documents_validated.jsonl
    Validated documents: <count>

Invalid documents fail loudly and do not write the validated output file.

## Why this matters

The retrieval system will treat indexed chunks as evidence. That means validation must happen before chunking and indexing. A malformed document is not just a bad row; it can become bad context, and bad context becomes bad reasoning.

This checkpoint creates the gate that protects later retrieval from corrupted text, weak lineage, missing metadata, and unstable hashes.

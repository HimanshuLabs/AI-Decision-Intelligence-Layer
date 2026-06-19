# Project 5 Operations Runbook

This runbook documents local operational commands for the AI Decision Intelligence Layer.

Project 5 is local-first. Runtime artifacts under `data/generated/` are generated outputs and must not be committed unless a deliberate sample artifact is created later.

## Incremental vector indexing

### Purpose

Incremental indexing keeps the local vector index fresh without blindly rebuilding every record.

The local flow is:

```text
chunks.jsonl
    -> deterministic local embeddings
    -> changed-document detection
    -> idempotent vector index snapshot update
    -> persisted watermark state

The current implementation is local and deterministic. It does not call paid APIs, cloud vector databases, OpenAI, Pinecone, Milvus Cloud, Databricks, AWS, GCP, or any external service.

Command

Run from the repository root:

source .venv/bin/activate

python scripts/incremental_index.py \
  --chunks data/generated/chunks.jsonl \
  --index-dir data/generated/vector_index \
  --state-dir data/generated/state

Optional arguments:

--collection-name project5_local
--index-version local-index-v001
--dimension 64
Runtime outputs

The command writes or updates:

data/generated/vector_index/vectors.npy
data/generated/vector_index/documents.jsonl
data/generated/vector_index/manifest.json
data/generated/state/watermarks.json

These are runtime artifacts. They should stay ignored by Git.

Expected first run

When no prior watermark state exists, unchanged prior state cannot be detected yet.

Expected shape:

incremental_index requested=2 upserted=2 skipped=0 late_or_reprocessed=0 vector_count=2 collection=project5_local index_version=local-index-v001 ...

Meaning:

requested: embedding records evaluated
upserted: records inserted or replaced in the local vector index snapshot
skipped: records skipped because persisted state proved they were unchanged
late_or_reprocessed: records whose ingestion timestamp is at or behind the source high-watermark
vector_count: total documents in the local vector snapshot after the run
Expected second run

When the same chunks are indexed again, the command should be idempotent.

Expected shape:

incremental_index requested=2 upserted=0 skipped=2 late_or_reprocessed=2 vector_count=2 collection=project5_local index_version=local-index-v001 ...

This means the records were seen before and did not change.

The late_or_reprocessed=2 value is expected in this local smoke path because both records are now at or behind the persisted high-watermark. It does not mean they were re-upserted. upserted=0 is the important idempotency signal.

Changed document behavior

A record is selected for upsert when any of these change:

text/content hash
chunk hash
source document hash
embedding model
embedding model version
index version

A new document ID is also selected for upsert.

Unchanged records are skipped.

Watermark state

Watermark state is stored at:

data/generated/state/watermarks.json

The state tracks:

collection name
index version
schema version
source high-watermarks
indexed document IDs
content hash
chunk hash
source document hash
source project/system/entity/record ID
embedding model/version
event timestamp
ingestion timestamp
indexed timestamp

High-watermarks are tracked per source key:

source_project.source_system.source_entity

Example:

project1.local_file.events_sample

Watermarks only move forward. Late or reprocessed records do not move a watermark backward.

Index snapshot

The local vector index snapshot is stored at:

data/generated/vector_index/

Current files:

vectors.npy
documents.jsonl
manifest.json

The manifest includes:

backend name
collection name
index version
dimension
input SHA-256
source input path
vector count
upserted count
skipped count
updated timestamp
Failure handling

If the script fails before writing state, rerun the command after fixing the error.

If vectors.npy, documents.jsonl, and manifest.json become inconsistent, rebuild only generated index/state artifacts:

rm -rf data/generated/vector_index data/generated/state

python scripts/incremental_index.py \
  --chunks data/generated/chunks.jsonl \
  --index-dir data/generated/vector_index \
  --state-dir data/generated/state

Only remove generated index/state artifacts. Do not remove source code, tests, contracts, docs, or sample source records.

Validation

Run:

python -m pytest tests/test_incremental_indexing.py -q
python -m pytest -q
python -m ruff check .

Expected shape after Checkpoint 14:

incremental indexing tests pass
full test suite passes
ruff passes
Git guard

Before committing, verify generated artifacts are still ignored:

git status --ignored -sb | grep -E 'data/generated|vector_index|state' || true

Expected generated files should appear as ignored with !!, not staged with A.

Implemented

Implemented locally:

watermark state model
indexed document state
changed-document detection
late/reprocessed detection
idempotent skip behavior
incremental local indexing CLI
local vector index snapshot rewrite
index version metadata
runtime state persistence
retrieval API integration through /documents/search, /retrieve, and /answer
local grounded answer generation with mock provider
optional local Ollama answer smoke with llama3.2:3b
Not implemented yet

Not implemented yet:

PostgreSQL-backed watermark store
delete/tombstone propagation
partial shard compaction
concurrent writer locking
Airflow orchestration
Prometheus metrics
cloud vector database integration

Those are future checkpoints. Do not claim them as implemented. Retrieval API integration and grounded answer generation are now implemented locally. Endpoint operations are documented in `docs/retrieval_api_operations.md`.


## Retrieval and grounded answer API

Detailed endpoint operations live in:

```text
docs/retrieval_api_operations.md
```

Current local status:

- `/documents/search` returns retrieved evidence only.
- `/retrieve` returns retrieved evidence only and never includes an `answer` field.
- `/answer` retrieves evidence first and then generates a grounded answer.
- The default `/answer` provider is `mock`, which is safe for CI and local tests.
- The optional live provider is `ollama` with `llama3.2:3b`.
- Empty retrieval returns insufficient evidence and does not call the provider.
- Runtime artifacts under `data/generated/vector_index/` remain ignored by Git.

Local API port:

```text
127.0.0.1:8005
```

Ollama runtime for optional local answer smoke:

```text
127.0.0.1:11434
```

The Ollama path is optional. Do not make CI, unit tests, or default validation depend on a live model server.

## Local alert evaluation

Use the local alert evaluation script to check deterministic Project 5 alert
rules from local runtime artifacts.

Dry-run command:

    python scripts/evaluate_alerts.py --dry-run

Dry-run mode prints a JSON summary and does not write alert JSONL files.

To append triggered local alert events:

    python scripts/evaluate_alerts.py \
      --manifest-path data/generated/vector_index/manifest.json \
      --output-path data/generated/alerts/alert_events.jsonl

The default output path is `data/generated/alerts/alert_events.jsonl`.
Generated alert files under `data/generated/alerts/` are local runtime artifacts
and must not be staged or committed.

Boundary:

- no Prometheus scraping
- no Prometheus alert rule files
- no Alertmanager
- no PostgreSQL alert persistence
- no Slack/email/webhook delivery
- no API alert-history endpoint

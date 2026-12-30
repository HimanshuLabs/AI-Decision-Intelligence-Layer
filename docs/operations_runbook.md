# AI-Decision-Intelligence-Layer Operations Runbook

This runbook documents local operational commands for the AI Decision Intelligence Layer.

This repository is local-first. Runtime artifacts under `data/generated/` are generated outputs and must not be committed unless a deliberate sample artifact is created later.

## Running tests

Run the test suite and Ruff through the container recipe documented in
[`docs/ci_cd_validation.md`](ci_cd_validation.md#running-tests-locally):

```bash
docker run --rm -v "$PWD":/src:ro python:3.14-slim sh -c 'mkdir /w && tar -C /src --exclude=./.venv --exclude=./.git --exclude=./data/generated --exclude=./.venv-airflow --exclude=./.airflow-local -cf - . | tar -C /w -xf - && cd /w && pip install -q pip==25.3 && pip install -q -e ".[dev]" --constraint constraints.txt && python -m pytest -q -p no:cacheprovider && python -m ruff check .'
```

Every `python ...` command in this runbook runs inside the container recipe above, never on the host.

The `python -m pytest ...` and `python -m ruff check .` lines in the
validation sections below describe what to run; run them inside that
container rather than with host Python.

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
```

The current implementation is local and deterministic. It does not call paid APIs, cloud vector databases, OpenAI, Pinecone, Milvus Cloud, Databricks, AWS, GCP, or any external service.

### Command

Run from the repository root:

```bash
source .venv/bin/activate

python scripts/incremental_index.py \
  --chunks data/generated/chunks.jsonl \
  --index-dir data/generated/vector_index \
  --state-dir data/generated/state
```

Optional arguments:

```text
--collection-name project5_local
--index-version local-index-v001
--dimension 64
```

### Runtime outputs

The command writes or updates:

```text
data/generated/vector_index/vectors.npy
data/generated/vector_index/documents.jsonl
data/generated/vector_index/term_statistics.json
data/generated/vector_index/manifest.json
data/generated/state/watermarks.json
```

These are runtime artifacts. They should stay ignored by Git.

### Expected first run

When no prior watermark state exists, unchanged prior state cannot be detected yet.

Expected shape:

```text
incremental_index requested=2 upserted=2 skipped=0 late_or_reprocessed=0 vector_count=2 collection=project5_local index_version=local-index-v001 ...
```

Meaning:

```text
requested: embedding records evaluated
upserted: records inserted or replaced in the local vector index snapshot
skipped: records skipped because persisted state proved they were unchanged
late_or_reprocessed: records whose ingestion timestamp is at or behind the source high-watermark
vector_count: total documents in the local vector snapshot after the run
```

### Expected second run

When the pipeline runs again on unchanged sources, or the same chunks are indexed
again, the command should be idempotent. Document and chunk hashes cover stable
content only, so a new extraction time alone does not cause an upsert.

Expected shape:

```text
incremental_index requested=2 upserted=0 skipped=2 late_or_reprocessed=2 vector_count=2 collection=project5_local index_version=local-index-v001 ...
```

This means the records were seen before and did not change.

The late_or_reprocessed=2 value is expected in this local smoke path because both records are now at or behind the persisted high-watermark. It does not mean they were re-upserted. upserted=0 is the important idempotency signal.

A full pipeline re-run on unchanged sources reports late_or_reprocessed=0, because each record gets a new ingestion timestamp, while re-indexing the same chunks file reports the records as late or reprocessed.

### Changed document behavior

A record is selected for upsert when any of these change:

- text/content hash
- chunk hash
- source document hash
- embedding model
- embedding model version
- index version

A new document ID is also selected for upsert.

Unchanged records are skipped.

### Deleted records

By default the command removes nothing. A record that is no longer in the input stays in the index.

With --delete-missing the command removes an index entry, and its watermark state, only when both of these hold:

- the entry belongs to a source (project, system, entity) that has at least one record in the input
- the document ID of the entry is not in the input

Entries from sources that the input does not contain are never removed. An empty input fails and changes nothing. The run is refused, and nothing is changed, when it would remove more than --max-delete-fraction (default 0.5) of the indexed entries from the sources in the input. A delete never moves a high watermark.

The output line ends with deleted=<count> dimension=<n>. scripts/run_local_pipeline.py passes the option to the index stage when it is started with --delete-missing.

### Embedding dimension

The command refuses to run, before writing anything, when --dimension differs from the dimension of the existing index or watermark state. The error names both dimensions. To rebuild at a new dimension, remove the generated index and state directories and run the full pipeline again. For the sample index only. An index that holds pipeline records is rebuilt in a new directory; see 'Rebuilding the index after a source was replaced'.

### Watermark state

Watermark state is stored at:

```text
data/generated/state/watermarks.json
```

The state tracks:

- collection name
- index version
- schema version
- source high-watermarks
- indexed document IDs
- content hash
- chunk hash
- source document hash
- source project/system/entity/record ID
- embedding model/version
- event timestamp
- ingestion timestamp
- indexed timestamp

High-watermarks are tracked per source key:

```text
source_project.source_system.source_entity
```

Example:

```text
project1.local_file.events_sample
```

Watermarks only move forward. Late or reprocessed records do not move a watermark backward.

### Index snapshot

The local vector index snapshot is stored at:

```text
data/generated/vector_index/
```

Current files:

```text
vectors.npy
documents.jsonl
term_statistics.json
manifest.json
```

The manifest includes:

- backend name
- collection name
- index version
- dimension
- embedding provider, model, and model version
- input SHA-256
- source input path
- vector count
- upserted count
- skipped count
- deleted count
- updated timestamp

### Failure handling

Index writes are atomic. The command stages complete new copies of vectors.npy, documents.jsonl, term_statistics.json, and manifest.json beside the live files, and then renames them into place. The manifest records the SHA-256 of every data file. If the command stops at any point, readers still see the complete previous index or the complete new one. Run the command again: it finishes or removes the interrupted write by itself, and it indexes again any record whose state does not match the index.

Readers (search, the API, the status check, and alert evaluation) verify the data files against the manifest and refuse an index that does not match. They never write, so the index directory can be mounted read-only.

term_statistics.json holds the document count and the document frequency of every term, counted by the command from the documents it writes. The search uses it for query_term_coverage. An index written before this file existed has none and stays valid: the search, GET /ready, GET /index/status, GET /index/summary and the index gauges treat it exactly as before, and the search counts the terms itself on every search. Measured on the development machine on 2026-11-18, on an earlier and smaller index, that count took about 200 ms of a search of about 560 ms, and a search that read the stored file took about 355 ms; the cost of the count grows with the number of documents. The file appears the next time the command writes the index. If the manifest names the file and the file is missing or does not match its hash, the index is inconsistent, as with the other data files.

Only one writer can run at a time. A second one stops at once with "another index writer is running" and changes nothing. The lock file is a sibling of the index directory, named .vector_index.writer.lock.

If the watermark state exists but the index files are missing, the command rebuilds the index from its input, but only when the input holds every entry the state names. Otherwise it stops with "the index is missing" and changes nothing, because the new index would lack the sources that are not in the input. Put the index directory back from a copy, or rebuild it in a new directory; see 'Rebuilding the index after a source was replaced'.

If vectors.npy, documents.jsonl, term_statistics.json, and manifest.json become inconsistent, rebuild only generated index/state artifacts:

For the sample index only. An index that holds pipeline records is rebuilt in a new directory; see 'Rebuilding the index after a source was replaced'.

```bash
rm -rf data/generated/vector_index data/generated/state

python scripts/incremental_index.py \
  --chunks data/generated/chunks.jsonl \
  --index-dir data/generated/vector_index \
  --state-dir data/generated/state
```

Only remove generated index/state artifacts. Do not remove source code, tests, contracts, docs, or sample source records.

### Validation

Run:

```bash
python -m pytest tests/test_incremental_indexing.py -q
python -m pytest -q
python -m ruff check .
```

Expected shape after Checkpoint 14:

- incremental indexing tests pass
- full test suite passes
- ruff passes

### Git guard

Before committing, verify generated artifacts are still ignored:

```bash
git status --ignored -sb | grep -E 'data/generated|vector_index|state' || true
```

Expected generated files should appear as ignored with !!, not staged with A.

### Implemented

Implemented locally:

- watermark state model
- indexed document state
- changed-document detection
- late/reprocessed detection
- idempotent skip behavior
- incremental local indexing CLI
- local vector index snapshot rewrite
- index version metadata
- runtime state persistence
- retrieval API integration through /documents/search, /retrieve, and /answer
- local grounded answer generation with mock provider
- optional local Ollama answer smoke with llama3.2:3b

Implemented separately after this original runbook section:

- Local Airflow orchestration; see `docs/airflow_local_runtime.md`.
- API Docker runtime; see `docs/docker_api_runtime.md`.
- Prometheus metrics and local Grafana dashboard provisioning; see
  `docs/retrieval_api_operations.md`.
- Deterministic RAG evaluation runner; see `docs/rag_evaluation.md`.
- Deterministic local alert evaluation; see `docs/local_alerting.md`.

Still not implemented:

- PostgreSQL-backed watermark store
- tombstone propagation from upstream delete events
- partial shard compaction
- cloud vector database integration

The remaining items are future work. Do not claim them as implemented.
Retrieval API integration, grounded answer generation, local Airflow
orchestration, the API Docker runtime, Prometheus/Grafana observability,
deterministic RAG evaluation, and deterministic local alert evaluation are
implemented locally. Endpoint operations are documented in
`docs/retrieval_api_operations.md`.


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

Use the local alert evaluation script to check deterministic AI-Decision-Intelligence-Layer alert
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

## Local operations scripts

This repository includes local-first operations scripts for running and inspecting the RAG artifact pipeline. These scripts remain operator utilities, not production schedulers. Local Airflow orchestration and the API Docker runtime are implemented separately and do not replace the scripts as direct debugging and recovery entry points.

### Pipeline status check

Use this when you need a read-only health view of local generated artifacts:

```bash
python scripts/check_pipeline_status.py --repo-root . --pretty
```

This script checks:

- `data/generated/source_extracts.jsonl`
- `data/generated/documents.jsonl`
- `data/generated/documents_validated.jsonl`
- `data/generated/chunks.jsonl`
- `data/generated/vector_index/`
- `data/generated/state/watermarks.json`
- optional `data/generated/alerts/alert_events.jsonl`

Expected healthy status:

```text
"status": "ok"
"failed_required_artifact_count": 0
```

Missing optional alert events are allowed because alert JSONL output is created only when local alert evaluation is run in write mode and a rule triggers. `optional_warning_count` counts optional files that are missing or cannot be read. It does not count alerts, and it is 1 on a healthy run without alerts.

Alerts have two fields of their own:

- `alerts_since_index_write`: alerts in the file that were raised since the index was last written and are not resolved. The file only grows, so older alerts are left out.
- `highest_alert_severity`: the highest severity among them, or `null`.

They change neither `status` nor the exit code, which are about the artifacts.

Boundary:

- read-only
- no API required
- no Ollama required
- no Prometheus or Grafana required
- no generated artifact is committed

### Local API smoke check

Use this after starting the AI-Decision-Intelligence-Layer API locally:

```bash
python -m uvicorn project5_ai.api.app:app --host 127.0.0.1 --port 8005
```

Then run:

```bash
python scripts/smoke_api.py --base-url http://127.0.0.1:8005 --pretty
```

The smoke check verifies:

- `GET /health`
- `GET /metrics`
- `POST /retrieve`
- `POST /answer` with the mock provider
- metrics presence after retrieve and answer requests

Boundary:

- does not start the API
- does not require Ollama
- does not require paid APIs
- does not require Prometheus or Grafana to be running
- expects a running local API on the provided base URL

### Local RAG pipeline runner

The runner delegates to existing local scripts. It does not start or manage
the separate local Airflow runtime, the API Docker runtime, Kubernetes, cloud
orchestration, paid APIs, or Ollama-dependent logic.


Use this to run the local artifact pipeline end to end:

```bash
python scripts/run_local_pipeline.py --repo-root . --mode sample --pretty
```

Dry-run the planned commands first:

```bash
python scripts/run_local_pipeline.py --repo-root . --mode sample --dry-run --pretty
```

Run one stage only:

```bash
python scripts/run_local_pipeline.py --repo-root . --stage status --pretty
```

Full pipeline order:

```text
preflight
extract
generate
validate
chunk
index
evaluate
alerts
status
```

`--mode project4`, `--mode project1` and `--mode lakehouse` leave out `evaluate`, whose questions describe the sample corpus.

The runner delegates to the existing stage scripts:

- `scripts/extract_sources.py`
- `scripts/generate_documents.py`
- `scripts/validate_documents.py`
- `scripts/chunk_documents.py`
- `scripts/incremental_index.py`
- `scripts/check_pipeline_status.py`

Boundary:

- local-first
- no Ollama required
- no paid APIs required
- no API required
- no Prometheus or Grafana required
- generated runtime artifacts stay under `data/generated/`
- generated runtime artifacts must not be staged or committed

### ML-Pipeline-Anomaly-Detection pipeline run

`--mode project4` runs eight stages: preflight, extract, generate, validate,
chunk, index, alerts, status. The evaluate stage is left out because its
dataset describes the sample corpus; run it by hand with `--stage evaluate`.

Python is not run on the host, so the run happens in a container as your own user.
The password comes only from the pgpass file; `PGPASSWORD` must not be set.

`GEN` is the directory the run writes into: `data/generated` by default, a new directory outside it for a rebuild (next sections).

```bash
cd AI-Decision-Intelligence-Layer
PGPASS="$HOME/.config/project5/project4.pgpass"
stat -c '%a %U' "$PGPASS"                                  # expect 600 and your user
awk -F: '{print NF, $1, $2, $3, $4}' "$PGPASS"             # fields 1-4 only
mkdir -p "${GEN:-$PWD/data/generated}"

run_p4() {
  docker run --rm --network host \
    --user "$(id -u):$(id -g)" -e HOME=/tmp \
    -v "$PWD":/src:ro \
    -v "${GEN:-$PWD/data/generated}":/generated \
    -v "$PGPASS":/run/project4.pgpass:ro \
    -e PGPASSFILE=/run/project4.pgpass \
    python:3.14-slim sh -c 'mkdir /tmp/w && tar -C /src --exclude=./.venv --exclude=./.git --exclude=./data/generated --exclude=./.venv-airflow --exclude=./.airflow-local -cf - . | tar -C /tmp/w -xf - && ln -s /generated /tmp/w/data/generated && cd /tmp/w && python -m venv /tmp/venv && /tmp/venv/bin/pip install -q pip==25.3 && /tmp/venv/bin/pip install -q -e ".[project4]" --constraint constraints.txt && /tmp/venv/bin/python scripts/run_local_pipeline.py --repo-root . --mode project4 --pretty '"$*"
}

run_p4
run_p4

find data/generated ! -user "$(id -un)" | head             # expect no output
git status --porcelain                                     # expect nothing new outside ignored paths
```

What to expect:

- The first run upserts every chunk.
- The second run on unchanged views reports `upserted=0`.
- Chunks left over from a document that got shorter are removed on every run.
  `--delete-missing` is only needed to remove documents that left the views.
- The report of the run carries `source_reads`, and the extract line ends with
  `truncated=<number of truncated sources>`. The same three values per source
  (`records_read`, `slice_limit`, `truncated`) are written to
  `source_extract_summary.json` and to the index manifest. The predictions
  entry also carries `batch_run_id` and `selection_row_count`, and its message
  in the summary names the run and its `recorded_at`, or says that the anomaly platform
  holds no batch run.
- A second run is incremental only while the latest batch run is the same.
  After a new batch run, rebuild instead (next section).

### Real-time-personalization-pipeline run

`--mode project1` reads the feature API of [Real-time-personalization-pipeline] on `127.0.0.1:8000`, so that API must be running. It needs no password file.

```bash
run_mode() {   # run_mode sample|project1 [pipeline options]
  mode="$1"; shift
  docker run --rm --network host \
    --user "$(id -u):$(id -g)" -e HOME=/tmp \
    -v "$PWD":/src:ro \
    -v "${GEN:-$PWD/data/generated}":/generated \
    python:3.14-slim sh -c 'mkdir /tmp/w && tar -C /src --exclude=./.venv --exclude=./.git --exclude=./data/generated --exclude=./.venv-airflow --exclude=./.airflow-local -cf - . | tar -C /tmp/w -xf - && ln -s /generated /tmp/w/data/generated && cd /tmp/w && python -m venv /tmp/venv && /tmp/venv/bin/pip install -q pip==25.3 && /tmp/venv/bin/pip install -q -e . --constraint constraints.txt && /tmp/venv/bin/python scripts/run_local_pipeline.py --repo-root . --mode '"$mode"' --pretty '"$*"
}

run_mode project1
```

The read takes the first 1,000 users and is reported as truncated when more exist; see `docs/data_sources.md`.

### Batch-Lakehouse-Marketing-Analytics marts run

`--mode lakehouse` reads the `marts` schema of [Batch-Lakehouse-Marketing-Analytics]
on `127.0.0.1:5434` as `p2_reader`, so its database must be running. The password
comes only from a pgpass file of its own; `PGPASSWORD` must not be set. The read
takes about four minutes: the marts are views the lakehouse computes on each read.

```bash
PGPASS2="$HOME/.config/project5/project2.pgpass"
stat -c '%a %U' "$PGPASS2"                                 # expect 600 and your user

run_lakehouse() {
  docker run --rm --network host \
    --user "$(id -u):$(id -g)" -e HOME=/tmp \
    -v "$PWD":/src:ro \
    -v "${GEN:-$PWD/data/generated}":/generated \
    -v "$PGPASS2":/run/project2.pgpass:ro \
    -e PGPASSFILE=/run/project2.pgpass \
    python:3.14-slim sh -c 'mkdir /tmp/w && tar -C /src --exclude=./.venv --exclude=./.git --exclude=./data/generated --exclude=./.venv-airflow --exclude=./.airflow-local -cf - . | tar -C /tmp/w -xf - && ln -s /generated /tmp/w/data/generated && cd /tmp/w && python -m venv /tmp/venv && /tmp/venv/bin/pip install -q pip==25.3 && /tmp/venv/bin/pip install -q -e ".[project4]" --constraint constraints.txt && /tmp/venv/bin/python scripts/run_local_pipeline.py --repo-root . --mode lakehouse --pretty '"$*"
}

run_lakehouse
```

The `project4` extra is the database driver; the anomaly platform is not read.
A second run on unchanged marts reports `upserted=0`. The customer read is a
truncated slice and says so in `source_reads`; see `docs/data_sources.md`.

### Rebuilding the index after a source was replaced

Use this when most records of a source are new, for example after the feature pipeline
was reloaded with other users.

Every ML-Pipeline-Anomaly-Detection refresh after a new batch run is such a rebuild. The
predictions source holds the anomalies of the latest batch run only, and every
run writes new prediction ids, so a new run replaces every record of the
source. An incremental run would add the new run's anomalies and keep the old
run's, which are no longer part of what the source says, so the index stage
refuses it: when the index would still hold prediction documents that the read
does not contain, it stops before writing anything, names the source, the
number of those documents and the batch run of the read, and says to build a
fresh index. The same refusal stops an ML-Pipeline-Anomaly-Detection run on an index built before
batch runs were read. `--delete-missing` removes the old run's documents only
while they are under half of the indexed entries of all sources in the input;
do not rely on that.

`--delete-missing` is the wrong tool in either case: it
refuses to remove more than half of the indexed entries of the sources in its input, and that rule is not to be
relaxed for the occasion. Build a fresh index in a new directory instead, and
swap it in. A fresh directory cannot hold a stale record.

1. Build in a new, empty directory **outside** `data/generated` and outside the
   repository, in this order: the sample, then the anomaly-detection pipeline,
   then the personalization pipeline. All three write into the same new
   directory; none uses `--delete-missing`.

   ```bash
   GEN=<a new, empty directory outside the repository, as an absolute path>
   mkdir "$GEN"            # refuses an existing directory
   run_mode sample
   run_p4
   run_mode project1
   ```
2. Check the new directory before it is used: each run ended with status `ok`;
   `source_reads` in `$GEN/vector_index/manifest.json` shows the expected
   `records_read` per source; for every source, the number of documents in
   `vector_index/documents.jsonl` (distinct `metadata.parent_document_id`)
   equals its `records_read`. A document can have several chunks, so
   `vector_count` is not their sum. A repeat `run_p4` reports `upserted=0`.
3. Swap. Stop the API, move `data/generated` out of the repository under a dated
   name, move the new directory in, and start the API container again. The index
   is bind-mounted read-only (`docker-compose.api.yml`), so the container must be
   started again to see the new directory; the image does not change.

   ```bash
   docker compose -f docker-compose.api.yml stop api
   mv data/generated "<a dated directory outside the repository>"
   mv "$GEN" data/generated
   docker compose -f docker-compose.api.yml up -d --force-recreate api
   ```
4. Check the API: `GET /ready` answers 200 and `GET /index/summary` shows the
   new document count and batch run. Keep the dated directory until these checks
   pass.

Rebuild the image (`docker compose -f docker-compose.api.yml build api`) only when
`src/`, `scripts/search_vector_index.py`, `config/prompts.yaml`, `pyproject.toml`,
`constraints.txt` or `README.md` changed. The index is never in the image.

### Operator validation sequence

After changing operations scripts, run:

```bash
python -m pytest tests/test_check_pipeline_status_script.py -q -W error
python -m pytest tests/test_smoke_api_script.py -q -W error
python -m pytest tests/test_run_local_pipeline_script.py -q -W error
python scripts/run_local_pipeline.py --repo-root . --mode sample --dry-run --pretty
python scripts/run_local_pipeline.py --repo-root . --mode sample --pretty
python scripts/check_pipeline_status.py --repo-root . --pretty
python -m pytest -q
python -m ruff check .
```

Before committing, confirm generated artifacts are not tracked:

```bash
git ls-files   | grep -E '(^|/)(data/generated|__pycache__|\.pytest_cache|\.ruff_cache|\.venv|.*\.egg-info)(/|$)'   || echo "No generated/cache/venv poison tracked beyond allowed placeholders."
```

Current limitation:

- Local Airflow orchestration is implemented separately; see
  `docs/airflow_local_runtime.md`.
- The API Docker runtime is implemented separately; see
  `docs/docker_api_runtime.md`.
- A local kind Kubernetes runtime is implemented separately; see
  `docs/kubernetes_local_runtime.md`.
- Cloud deployment is not implemented in this checkpoint.
- Production Kubernetes deployment is not implemented in this checkpoint.
- Prometheus/Grafana do not need to be running for these scripts.

[Real-time-personalization-pipeline]: https://github.com/HimanshuLabs/Real-time-personalization-pipeline

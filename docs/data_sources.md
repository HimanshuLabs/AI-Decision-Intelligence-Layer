# AI-Decision-Intelligence-Layer Data Sources

## Purpose

This document defines the expected source inventory for this repository: the AI Decision Intelligence Layer.

This repository must not invent source state. Every source of the upstream repositories (Real-time-personalization-pipeline, Batch-Lakehouse-Marketing-Analytics and ML-Pipeline-Anomaly-Detection) must be treated as unavailable until it is verified locally. These contracts define what this repository expects, how each source should be checked, and how missing data should be handled.

This checkpoint documents source boundaries only. It does not implement connectors, ingestion, chunking, embeddings, vector indexing, retrieval, or LLM generation.

## Current implementation status

Implemented now:

- Source inventory package shell: `src/project5_ai/sources/`
- Source contract registry: `src/project5_ai/sources/inventory.py`
- Real-time-personalization-pipeline source contract: `contracts/project1_sources.yaml`
- Batch-Lakehouse-Marketing-Analytics source contract: `contracts/project2_project3_sources.yaml`
- ML-Pipeline-Anomaly-Detection source contract: `contracts/project4_sources.yaml`
- Contract tests: `tests/test_source_contracts.py`
- This documentation file

Current local boundaries:

- Local source probes
- PostgreSQL readers
- Kafka consumers
- Local file scanners
- dbt artifact parsers
- API probes
- metrics scrapers
- document generation
- chunk validation
- embedding generation
- vector indexing
- retrieval API integration

Not implemented now:

- No Real-time-personalization-pipeline ingestion by default. The user features can be read on request through the Real-time-personalization-pipeline feature API with `--mode project1`; the live run of 2026-11-30 is recorded in `contracts/project1_sources.yaml` under `verification`.
- No Batch-Lakehouse-Marketing-Analytics ingestion by default. Five relations of its `marts` schema can be read on request with `--mode lakehouse`; the live run of 2026-12-01 is recorded in `contracts/project2_project3_sources.yaml` under `verification`. Its warehouse schema, files, dbt artifacts and Power BI layer are not read.
- No ML-Pipeline-Anomaly-Detection ingestion by default. The three integration views can be read on request with `--mode project4`; the live run of 2026-11-30 is recorded in `contracts/project4_sources.yaml` under `verification`.
- No production indexing
- No LLM answer generation
- No claim that any upstream service is currently running

## Source availability rule

Every source starts as:

```text
contract_status: planned
runtime_availability: unverified
status: optional
availability: unverified
```

A source may only move from `unverified` to available after a local validation check proves it exists.

If a source is missing, stopped, corrupted, or not restored on the current machine, this repository must label it unavailable. It must not fabricate records to hide missing upstream data.

## Required RAG metadata

Every future AI-Decision-Intelligence-Layer document or chunk derived from these sources must carry lineage metadata.

Common required fields:

- `source_project`
- `source_system`
- `source_entity`
- `source_record_id`
- `event_timestamp` when available
- `ingestion_timestamp`
- `schema_version`
- `document_hash`
- `embedding_model_version`
- `pipeline_run_id`
- `domain_tag`

These fields are required so a future answer can be traced back from:

```text
answer -> retrieved chunk -> generated document -> source record -> source project
```

The LLM is not the source of truth. Retrieval is the source of truth. If retrieval has no relevant evidence, this repository must return insufficient evidence.

## Real-time-personalization-pipeline sources

It is the real-time personalization pipeline.

Expected local assumptions:

| Source area | Expected value |
|---|---|
| Repository hint | `Real-time-personalization-pipeline` |
| Kafka port | `9092` |
| PostgreSQL host | `127.0.0.1` |
| PostgreSQL port | `5433` |
| PostgreSQL database | `personalization_db` |
| PostgreSQL role | none assigned yet |
| FastAPI port | `8000` |
| Prometheus port | `9090` |
| Grafana port | `3000` |

The feature pipeline does not define a read-only role for consumers yet. This repository holds no
identity for the Real-time-personalization-pipeline database and only checks that the port is reachable.
This repository never uses the feature pipeline's owner role.

Expected source categories:

| Source ID | Type | Status now | Purpose |
|---|---|---|---|
| `project1.kafka.user_events` | Kafka stream | planned, unverified | Raw user behavior stream |
| `project1.kafka.user_events_dlq` | Kafka stream | planned, unverified | Failed event and replay evidence |
| `project1.postgres.user_features` | PostgreSQL table, not read by AI-Decision-Intelligence-Layer | planned, unverified | Serving feature context |
| `project1.files.bronze_silver_gold` | Local parquet dataset | planned, unverified | Historical stream-processing evidence |
| `project1.api.features` | FastAPI source, read with `--mode project1` | verified 2026-11-30 | Per-user feature context |
| `project1.files.events_sample` | Committed JSONL sample, read with `--mode sample` | sample (2 records) | Deterministic sample context |

Real-time-personalization-pipeline validation requirements:

- Check Kafka port `9092` before stream ingestion.
- Check topic availability before consuming events.
- Check PostgreSQL port `5433` before table ingestion.
- Check database `personalization_db` before reading features.
- Check local repository path before scanning files.
- Check FastAPI health before runtime probing.

### Reading the feature API

`--mode project1` on `scripts/extract_sources.py` and `scripts/run_local_pipeline.py`
reads the first 1,000 users, by ascending `user_id`, through the Real-time-personalization-pipeline API on
`127.0.0.1:8000` and nothing else. It sends `GET /health` once and then one
`GET /features` request with `limit=1000`. It opens no connection to the Real-time-personalization-pipeline
database or broker and does not probe or read the lakehouse or the anomaly platform.

- The host is fixed to `127.0.0.1`; no proxy is used and a redirect is an error.
- Every request has a 5 second timeout and nothing is retried.
- A walk is not a snapshot: every row must carry the same `features_computed_at`.
  If the feature pipeline publishes during the walk, the read fails; run it again.
- A row must hold exactly the 17 contract fields. A row with any other field,
  such as `user_name` or `membership_tier`, stops the read.
- `user_id` must be an integer and strictly increasing. Nothing assumes that
  the ids are contiguous or that the first one is 1.
- The read is a bounded slice, fixed in code: the first 1,000 users and nothing
  after them. When the feature pipeline holds more users the read is not refused; it is
  reported as truncated. That is decided from `next_after_user_id` of the page:
  the feature pipeline sets it only when a later user exists. No extra request is sent and
  no row after the slice is requested.
- A response over 2,000,000 bytes or slower than the timeout still fails the
  read. Those are hard stops; they never shorten a read.
- If any part of the read fails, the extract stage exits non-zero and the
  previous extract file is left untouched.
- One document is written per user. `recency_hours` and `features_computed_at`
  change on every Real-time-personalization-pipeline publish, so they are kept with the extract and left
  out of the document; an unchanged user is not re-indexed.
- The source was verified on 2026-11-30 with unauthenticated GET requests: the
  read took 1,000 users, user ids 5 to 1054, and was truncated, and one pipeline
  run indexed them. The evidence is recorded in `contracts/project1_sources.yaml`
  under `verification`.
- Verified does not mean that the feature pipeline is running now, that its data is correct,
  or that a walk is a database snapshot. The reader checks the health endpoint
  and every row again on each read.
- The Real-time-personalization-pipeline Kafka, PostgreSQL and file sources stay `planned, unverified`.

## Batch-Lakehouse-Marketing-Analytics sources (with its warehouse layer)

Batch-Lakehouse-Marketing-Analytics is the batch lakehouse and marketing analytics platform. Its warehouse, marts, SCD2, dbt, reporting, and BI layer is part of the same repository.

Expected local assumptions:

| Source area | Expected value |
|---|---|
| Repository hint | `Batch-Lakehouse-Marketing-Analytics` |
| PostgreSQL host | `127.0.0.1` |
| PostgreSQL port | `5434` |
| PostgreSQL database | `marketing_analytics` |
| PostgreSQL role | `p2_reader` (read-only) |
| Expected schemas | `warehouse`, `marts`, `audit` |

This repository identifies itself to the lakehouse as `p2_reader`, the read-only role
the lakehouse provides for consumers. That role can read `warehouse`, `marts`, and
`audit`. It cannot read `staging`, so `staging` is not an AI-Decision-Intelligence-Layer source, and
this repository does not ask the lakehouse to widen its grants.

Expected source categories:

| Source ID | Type | Status now | Purpose |
|---|---|---|---|
| `project2.files.lakehouse_outputs` | Local dataset | planned, unverified | Batch lakehouse evidence |
| `project3.postgres.warehouse` | PostgreSQL schema | planned, unverified | Trusted dimensional warehouse context |
| `project3.postgres.marts` | PostgreSQL schema | verified 2026-12-01 | Curated KPI/reporting context |
| `project3.dbt.artifacts` | dbt metadata artifacts | planned, unverified | Transformation lineage and test evidence |
| `project3.reporting.powerbi` | Report context | planned, unverified | Business-facing semantic context only |

### Reading the marts

`--mode lakehouse` reads five relations of the `marts` schema as `p2_reader`, in
one read-only, repeatable-read session, and nothing else. Before any row is read
the column signature of each relation is computed from the database catalog and
compared with the contract; a changed relation stops the whole read.

| Relation | Read | Records |
|---|---|---|
| `mart_campaign_performance` | every row | one per campaign, plus the two rows that are not a campaign: orders with no campaign, and orders whose campaign id is not in the campaign list |
| `mart_product_sales` | every row | one per product, plus the same two kinds of row |
| `mart_revenue_daily` | every row | one per day |
| `mart_customer_360` | a bounded slice: customer ids 5 to 1054 | one per customer, without name, e-mail, gender, age, loyalty points, language, city, state, country or membership tier |
| `mart_marketing_funnel` | only through summaries | none of its own |

Besides the rows, 17 fixed statements in
`src/project5_ai/sources/project2_summaries.py` compute KPI summary records in the
same snapshot: campaign totals and where all revenue came from, top and bottom
campaigns, every channel, campaign statuses, revenue totals, each month, top and
lowest days, the funnel in all and per channel, top products, each category, and
customers by tier, value segment and segment. Their rules:

- A campaign, product or customer total, rate or ranking covers named members
  only. Overall return on ad spend is the revenue of named campaigns divided by
  their ad spend (1.6307 on 2026-12-01); the revenue of orders with no campaign,
  and of orders with an unknown campaign id, is stated in a record of its own.
- A rate is computed from sums, never as an average of rates.
- A campaign with no ad spend has no return on ad spend and is left out of
  rankings by it.
- A month the data covers only in part says so.
- Every record states the date it is as of: the last day the lakehouse holds
  revenue for. Every amount is in INR.
- Web activity is not read from the campaign, product or customer relations: the
  lakehouse computes it from every web event on each read. The funnel summaries
  carry it per channel; the Real-time-personalization-pipeline records carry it
  per user.

The password is never handled here: libpq reads it from the pgpass file named by
`PGPASSFILE` (mode `0600`, host field `127.0.0.1`), and the reader refuses to run
while `PGPASSWORD` is set.

Batch-Lakehouse-Marketing-Analytics validation requirements:

- Check PostgreSQL port `5434` before warehouse ingestion.
- Check database `marketing_analytics` before reading schemas.
- Check schemas `warehouse`, `marts`, and `audit`.
- Check local Batch-Lakehouse-Marketing-Analytics repository path before file ingestion.
- Check dbt `dbt/target/` artifacts before lineage ingestion.
- Treat warehouse/mart records as stronger evidence than exported reports.

## ML-Pipeline-Anomaly-Detection sources

It is the ML pipeline and anomaly detection platform.

Expected local assumptions:

| Source area | Expected value |
|---|---|
| Repository hint | `ML-Pipeline-Anomaly-Detection` |
| PostgreSQL host | `127.0.0.1` |
| PostgreSQL port | `5435` |
| PostgreSQL database | `project4_ml` |
| PostgreSQL role | `project5_reader` (read-only) |
| Docker Compose API port | `8014` on the host (`8004` is the container-internal port and is not reachable from the host) |
| Kubernetes forwarded API port | `8015` |
| Grafana port | `3004` |

This repository connects to the anomaly platform only as `project5_reader`. The role name comes
from `PROJECT5_P4_PG_USER`, which may be unset, empty, or exactly
`project5_reader`; any other value is rejected. This repository has no password
variable for the anomaly platform. libpq reads the password from a pgpass file outside
this repository, named by `PGPASSFILE` (mode `0600`). The host field in that
file must be `127.0.0.1`, not `localhost`, so that it matches the address
this repository uses.

Expected source categories:

| Source ID | Type | Status now | Purpose |
|---|---|---|---|
| `project4.postgres.model_metadata` | PostgreSQL view in schema `integration` | verified 2026-11-30 | Model registry and active-model context |
| `project4.postgres.prediction_outputs` | PostgreSQL view in schema `integration` | verified 2026-11-30 | Anomaly labels and scores |
| `project4.postgres.drift_validation_rollback` | PostgreSQL view in schema `integration` | verified 2026-11-30 | Drift, validation, and rollback evidence |
| `project4.api.inference_service` | FastAPI source | planned, unverified | Runtime inference and model-operation context |
| `project4.api.metrics` | Metrics endpoint | planned, unverified | API/model observability signals |
| `project4.files.docs_reports` | Markdown/JSON artifacts | planned, unverified | Validation docs and operational runbooks |

ML-Pipeline-Anomaly-Detection validation requirements:

- Check PostgreSQL port `5435` before ML metadata ingestion.
- Check database `project4_ml` before reading the `integration` views.
- Check API health on `127.0.0.1:8014` (or `8015` during an ML-Pipeline-Anomaly-Detection kind run) before API probing.
- Check `/model/active` before using active-model context.
- Check `/metrics` before metrics ingestion.
- Check local ML-Pipeline-Anomaly-Detection repository path before documentation ingestion.
- Treat database records and validation artifacts as stronger evidence than point-in-time API probes.

### Reading the integration views

`--mode project4` on `scripts/extract_sources.py` and `scripts/run_local_pipeline.py`
reads the three `integration` views through the read-only reader and nothing else.
It does not probe or read the feature pipeline or the lakehouse.

- `model_metadata`: every row. More than 5,000 rows is refused, never cut.
- `prediction_outputs`: a bounded slice, fixed in code. Only rows where
  `is_anomaly` is true, only from the latest batch run, and at most 2,000 of
  them. A batch run is named by `batch_run_id`; the latest one is the run whose
  rows have the greatest `recorded_at`. Online predictions are not indexed.
  They have no `batch_run_id`, so they belong to no batch run and are not read.
  The read records the run it took: `batch_run_id` and `selection_row_count`
  (the anomalies of that run before the 2,000 limit) are written next to
  `records_read`, `slice_limit` and `truncated` for this source. When the anomaly platform
  holds no batch run, the read gives no rows, is not truncated and records a
  null `batch_run_id`. Inside each `entity_type` the anomalies are
  ranked from the lowest `anomaly_score`, which is the most anomalous; the
  slice takes rank 1 of every `entity_type`, then rank 2, and so on, so a small
  `entity_type` is taken whole and the large ones share the rest equally.
- `drift_validation_rollback`: a bounded slice, fixed in code: the newest 1,000
  rows by `event_timestamp`.
- In the index built on 2026-11-30 the drift view held 349 rows, all read: for
  v004, 174 drift rows and 1 rollback row; for v007, 87 drift rows; for v008,
  87 drift rows. v006 has none.
- The database orders and cuts both slices, so the reader never fetches more
  rows than a slice holds. A slice that leaves rows behind is reported as
  truncated; it is not refused.
- If any part of the read fails, the extract stage exits non-zero and the
  previous extract file is left untouched.
- Timestamps are written in UTC, decimals as fixed-point text, UUIDs as text.
- The three views were verified on 2026-11-30 as `project5_reader`: their
  column signatures matched, and a full `--mode project4` run indexed the
  registry (8 records), 2,000 of the 59,255 anomalies of batch run
  5d77423e-65a7-4cec-92d2-8d2b32ffa0aa, and the drift view (349 rows). The evidence is recorded in `contracts/project4_sources.yaml` under
  `verification`.
- A signature covers column names, types and order, not the rows. Verified does
  not mean that the anomaly platform is running now or that its data is correct. The
  reader checks the signatures again before every read.
- The ML-Pipeline-Anomaly-Detection API, metrics and file sources stay `planned, unverified`.

## Fallback sample data policy

Fallback sample data is allowed only for deterministic tests.

Rules:

- Sample data must be explicitly labeled `sample`.
- Sample data must never be presented as real upstream data.
- Sample data must not be indexed into a production vector store.
- The local index under `data/generated/` is not a production vector store. It may hold sample documents next to ML-Pipeline-Anomaly-Detection documents; each document carries its `source_project`.
- Sample data must not be used to claim source availability.
- Sample data may be used to test validators, parsers, chunking rules, and deterministic embedding providers.

If real upstream data is missing, this repository should say the source is unavailable or insufficient evidence exists.

## Retrieval and generation boundary

This repository is not a chatbot over vibes. It is a retrieval-first data platform layer.

Correct future flow:

```text
verify source -> ingest source record -> generate document -> validate chunk -> embed -> index -> retrieve -> answer from retrieved evidence
```

Incorrect flow:

```text
ask LLM -> invent missing project data -> present guess as fact
```

The LLM may only reason after retrieval. It must cite or expose source evidence through retrieved chunks and metadata.

## Cost and locality boundary

This source inventory is local-first.

Current contracts assume local services, local files, and local PostgreSQL ports. Paid APIs, managed vector databases, cloud services, and external LLMs are optional future integrations. They must remain config-driven and must not be required for tests.

## Completion status

Checkpoint 4 source inventory status:

| Component | Status |
|---|---|
| Source contracts | implemented |
| Source documentation | implemented |
| Contract tests | implemented |
| Runtime source probing | planned |
| Ingestion connectors | planned |
| RAG indexing | planned |
| Retrieval API usage | planned |
| LLM usage | planned |

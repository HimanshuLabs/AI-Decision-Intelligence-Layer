# Scale run evidence

On 2026-11-27 the index of this repository was rebuilt from empty against the
scaled platform. On 2026-11-28 the index was rebuilt again from empty against
the same upstream state, after the document text was changed to name the
upstream repositories; every document text equals the 27 Nov text apart from
that leading name. Later that day the model registry was read again after the
anomaly-detection pipeline, at commit 5687441, renamed a note in one registry
record; one document changed, and every check, the tuning totals and the
holdout totals stayed the same. This file records what was read, what the
index holds, the checks it passed and the evaluation totals on it, as check
names, counts and hashes only. It holds no data row, no question text and no
machine path.

Scope: synthetic data, one local machine (16 threads), not production. CI builds
and tests the code on the two-record sample index; it does not prove the scale.
The scale evidence is this one local run.

## Upstream at the time of the read

- [Batch-Lakehouse-Marketing-Analytics] built the synthetic shop of about 4 lakh
  (400,000) customers that both upstreams use. This repository does not read the
  batch lakehouse.
- [Real-time-personalization-pipeline], at commit b6cf1dd, served features for
  3,83,965 active users. This repository read the first 1,000 (user ids 5 to
  1054), reported as truncated.
- [ML-Pipeline-Anomaly-Detection], at commit e40c564: model v007 in production,
  7 versions in the registry; latest batch run
  0cbe4b79-5fd9-4628-bb01-b7eeaf918cf7 with 59,255 anomalies; the prediction
  view held 2,388,413 rows and the drift view 262. This repository read the 7
  registry records, 2,000 of the 59,255 anomalies and all 262 drift rows.
- The 2,000 are a fixed slice, reported as truncated: inside each entity type
  the anomalies are ranked from the most anomalous, small entity types are
  taken whole, and the large ones share the rest.

## How the index was built

- From empty, in a new directory outside the live one, in the order sample,
  anomaly-detection pipeline, personalization pipeline; then checked and
  swapped in. The procedure is "Rebuilding the index after a source was
  replaced" in [`operations_runbook.md`](operations_runbook.md).
- A repeat run of the anomaly-detection read requested 2,269, upserted 0 and
  skipped 2,269; the index files stayed byte-identical.
- The slowest reader query took 4.6 s, against the 30 s statement timeout.
- After the swap, the API answered `GET /ready` with 200, and `GET /index/summary`
  showed 3,271 documents and the batch run.

## The index

3,271 documents, one chunk each:

| Source | Documents |
|---|---|
| sample events | 2 |
| model registry | 7 |
| predictions | 2,000 |
| drift, validation and rollback | 262 |
| user features | 1,000 |

Predictions per entity type:

| Entity type | Documents |
|---|---|
| campaign | 2 |
| customer | 645 |
| funnel_day | 56 |
| product | 8 |
| user | 645 |
| web_customer | 644 |

- Slice md5 `989a53032ea57c8854229f0ce938692e`: computed upstream before the
  build and equal after it.
- sha256 of the index files (the index of 2026-11-28):
  - documents `686a1b499b944f458d37975f5937128000a51f9d0a5e47398a2d4abdafe61a08`
  - vectors `bf3f1e04a2f8e00e2376da545617e0f3c382d22e13e040f9eb7233154811f739`
  - term_statistics `e8a0a45ae4746879e51124651f51efed70404bc74ba55228a1a689d2e3f5b7d6`

## Source reads

As recorded in the index manifest (`source_reads`):

| Source id | records_read | slice_limit | truncated | batch_run_id | selection_row_count |
|---|---|---|---|---|---|
| `project1.files.events_sample` | 2 | null | false | | |
| `project4.postgres.model_metadata` | 7 | null | false | | |
| `project4.postgres.prediction_outputs` | 2,000 | 2,000 | true | `0cbe4b79-5fd9-4628-bb01-b7eeaf918cf7` | 59,255 |
| `project4.postgres.drift_validation_rollback` | 262 | 1,000 | false | | |
| `project1.api.features` | 1,000 | 1,000 | true | | |

## Index checks

On 2026-11-27, 46 checks passed three times: on the new build, after the repeat
run, and on the live copy after the swap. On 2026-11-28 they passed on the new
build and on the live copy after the swap; the repeat run requested 2,269,
upserted 0, skipped 2,269 and left the index files byte-identical. They are:

- file presence (4);
- no staged or temporary files;
- the three sha256 values;
- the document count in four places: index entries, manifest `vector_count`,
  `vectors.npy` rows, term statistics `document_count`;
- term rule `terms_v1`;
- watermark documents;
- high watermarks: 5;
- largest `chunk_count`: 1;
- `source_reads` entries: 5;
- per source, for the 5 sources: documents, `records_read`, `slice_limit` and
  `truncated` (20);
- `batch_run_id`;
- `selection_row_count`: 59,255;
- prediction documents naming the run: 2,000;
- predictions that are not v007 anomalies: 0;
- predictions per entity type;
- slice md5;
- user id range: 5 to 1054;
- files naming a forbidden personal field: 0;
- files not owned by the user who ran the build: 0.

## Evaluation on this index

Mock provider, hybrid search, rerank, top 5. Details and rules are in
[`rag_evaluation.md`](rag_evaluation.md). The totals are those of the index of
2026-11-28.

| Set | Result |
|---|---|
| tuning, on-topic | 51 of 57 |
| tuning, off-topic | 43 of 43 refused; highest query term coverage 0.329, against the 0.40 floor |
| tuning, question injection | 6 of 6 refused |
| holdout, on-topic (run once, totals only) | 24 of 24 |
| holdout, off-topic (run once, totals only) | 24 of 24 refused, no provider call |

The test suite (2180 tests) passes; it runs on the sample index, not on this one.

## Contracts

The source contracts (`contracts/*.yaml`, under `verification`) were re-recorded
with these values on 2026-11-27.

[ML-Pipeline-Anomaly-Detection]: https://github.com/HimanshuLabs/ML-Pipeline-Anomaly-Detection
[Real-time-personalization-pipeline]: https://github.com/HimanshuLabs/Real-time-personalization-pipeline
[Batch-Lakehouse-Marketing-Analytics]: https://github.com/HimanshuLabs/Batch-Lakehouse-Marketing-Analytics

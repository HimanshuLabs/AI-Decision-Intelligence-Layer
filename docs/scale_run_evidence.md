# Scale run evidence

On 2026-11-27 the index of this repository was rebuilt from empty against the
scaled platform. On 2026-11-28 the index was rebuilt again from empty against
the same upstream state, after the document text was changed to name the
upstream repositories; every document text equals the 27 Nov text apart from
that leading name. Later that day the model registry was read again after the
anomaly-detection pipeline, at commit 5687441, renamed a note in one registry
record; one document changed, and every check, the tuning totals and the
holdout totals stayed the same. This file records what was read, what the
index of 2026-11-30 holds, the checks it passed and the evaluation totals on
it, as check names, counts and hashes only. It holds no data row, no question
text and no machine path.

On 2026-11-30, after the upstreams were re-run and the anomaly model retrained,
the index was rebuilt from empty, checked and swapped in. Against the index of
2026-11-28: the 2 sample documents and the 262 earlier drift documents are
identical, and 87 drift documents for v008 are new; registry documents v001 to
v006 are identical, v007 now reads archived and v008 is new; the 2,000
predictions are the same 2,000 entities with the same anomaly score, flag and
label, under the record ids of the new batch run; the 1,000 user documents are
the same users with the same values, and only the last event timestamp differs.

Scope: synthetic data, one local machine (16 threads), not production. CI builds
and tests the code on the two-record sample index; it does not prove the scale.
The scale evidence is this one local run.

## Upstream at the time of the read

- [Batch-Lakehouse-Marketing-Analytics] built the synthetic shop of about 4 lakh
  (400,000) customers that both upstreams use. This repository does not read the
  batch lakehouse.
- [Real-time-personalization-pipeline], at commit 68e1f13, served features for
  3,83,965 active users. This repository read the first 1,000 (user ids 5 to
  1054), reported as truncated.
- [ML-Pipeline-Anomaly-Detection], at commit b2a423e: model v008 in production,
  v007 archived, 8 versions in the registry; latest batch run
  5d77423e-65a7-4cec-92d2-8d2b32ffa0aa with 59,255 anomalies; the prediction
  view held 3,573,463 rows and the drift view 349. This repository read the 8
  registry records, 2,000 of the 59,255 anomalies and all 349 drift rows.
- The 2,000 are a fixed slice, reported as truncated: inside each entity type
  the anomalies are ranked from the most anomalous, small entity types are
  taken whole, and the large ones share the rest.

## How the index was built

- From empty, in a new directory outside the live one, in the order sample,
  anomaly-detection pipeline, personalization pipeline; then checked and
  swapped in. The procedure is "Rebuilding the index after a source was
  replaced" in [`operations_runbook.md`](operations_runbook.md).
- A repeat run of the anomaly-detection read requested 2,357, upserted 0 and
  skipped 2,357; the index files stayed byte-identical.
- The slowest reader query took 7.1 s, against the 30 s statement timeout.
- The personalization read upserted 1,000 and deleted 0, taking the index from
  2,359 to 3,359 documents.
- After the swap, the API answered `GET /ready` with 200, and `GET /index/summary`
  showed 3,359 documents and the batch run.

## The index

3,359 documents, one chunk each:

| Source | Documents |
|---|---|
| sample events | 2 |
| model registry | 8 |
| predictions | 2,000 |
| drift, validation and rollback | 349 |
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

- Slice md5 `95fb367101a837ecfe63da79e207217e`: computed upstream before the
  build and equal after it.
- sha256 of the index files (the index of 2026-11-30):
  - documents `a76da73d1d29399511292974d8745e2fd0442ec35612fd9686e76757eb1b1e3e`
  - vectors `6988f971d961e49ea5b016f742e858f09138f03f346fe7d35d4d87040eb14d5e`
  - term_statistics `36dfef5b006df39560421a64df3ae37180419a04f5a64742e01a30367182b091`

## Source reads

As recorded in the index manifest (`source_reads`):

| Source id | records_read | slice_limit | truncated | batch_run_id | selection_row_count |
|---|---|---|---|---|---|
| `project1.files.events_sample` | 2 | null | false | | |
| `project4.postgres.model_metadata` | 8 | null | false | | |
| `project4.postgres.prediction_outputs` | 2,000 | 2,000 | true | `5d77423e-65a7-4cec-92d2-8d2b32ffa0aa` | 59,255 |
| `project4.postgres.drift_validation_rollback` | 349 | 1,000 | false | | |
| `project1.api.features` | 1,000 | 1,000 | true | | |

## Index checks

On 2026-11-27, 46 checks passed three times: on the new build, after the repeat
run, and on the live copy after the swap. On 2026-11-28 they passed on the new
build and on the live copy after the swap; the repeat run requested 2,269,
upserted 0, skipped 2,269 and left the index files byte-identical. On
2026-11-30 they passed three times: on the new build, after the repeat run,
and on the live copy after the swap. They are:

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
- predictions that are not v008 anomalies: 0;
- predictions per entity type;
- slice md5;
- user id range: 5 to 1054;
- files naming a forbidden personal field: 0;
- files not owned by the user who ran the build: 0.

## Evaluation on this index

Mock provider, hybrid search, rerank, top 5. Details and rules are in
[`rag_evaluation.md`](rag_evaluation.md). The totals are those of the index of
2026-11-30.

| Set | Result |
|---|---|
| tuning, on-topic | 51 of 57 |
| tuning, off-topic | 43 of 43 refused; highest query term coverage 0.327, against the 0.40 floor |
| tuning, question injection | 6 of 6 refused |
| holdout, on-topic (run once, totals only) | 24 of 24 |
| holdout, off-topic (run once, totals only) | 24 of 24 refused, no provider call |

The test suite (2180 tests) passes; it runs on the sample index, not on this one.

## Contracts

The source contracts (`contracts/*.yaml`, under `verification`) were re-recorded
with these values on 2026-11-30.

[ML-Pipeline-Anomaly-Detection]: https://github.com/HimanshuLabs/ML-Pipeline-Anomaly-Detection
[Real-time-personalization-pipeline]: https://github.com/HimanshuLabs/Real-time-personalization-pipeline
[Batch-Lakehouse-Marketing-Analytics]: https://github.com/HimanshuLabs/Batch-Lakehouse-Marketing-Analytics

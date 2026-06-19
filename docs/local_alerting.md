# Local alerting layer

Project 5 includes a deterministic local alerting layer for RAG observability
signals. This layer is intentionally local-first and testable without external
services.

## Implemented locally

Implemented components:

- `AlertEvent` model contract.
- `AlertSeverity` values aligned with the metadata SQL schema:
  - `info`
  - `warning`
  - `critical`
- `AlertStatus` values aligned with the metadata SQL schema:
  - `open`
  - `acknowledged`
  - `resolved`
- local alert writers:
  - `InMemoryAlertEventWriter`
  - `JsonlAlertEventWriter`
- deterministic alert rule evaluation:
  - `AlertComparison`
  - `AlertRule`
  - `AlertRuleEvaluation`
  - `evaluate_alert_rules`
  - `triggered_alert_events`
- default Project 5 alert rules.
- local alert runner:
  - `AlertEvaluationRun`
  - `evaluate_and_write_alerts`

The local runner accepts caller-provided observations, evaluates local alert
rules, extracts triggered alert events, writes those events through the supplied
writer, and returns a traceable run result.

## Current default alert types

Default local rules cover:

| Alert type | Purpose |
| --- | --- |
| `stale_index` | Detect stale local vector index age. |
| `empty_retrieval_spike` | Detect spikes in empty retrieval outcomes. |
| `low_score_retrieval_spike` | Detect spikes in low-confidence retrieval outcomes. |
| `llm_provider_failure` | Detect local answer-generation provider failures. |
| `embedding_failure` | Detect embedding pipeline failures. |
| `chunk_validation_failure` | Detect chunk validation failures. |
| `eval_regression` | Detect RAG evaluation regressions. |

## Local execution flow

The implemented flow is:

    observations
      -> AlertRule evaluation
      -> AlertRuleEvaluation records
      -> triggered AlertEvent records
      -> AlertEventWriter
      -> AlertEvaluationRun

The alert layer does not invent observations. Observations must be supplied by a
caller, script, test, or future collector.

## Writers

`InMemoryAlertEventWriter` is for deterministic tests and local orchestration.

`JsonlAlertEventWriter` appends alert events to a local JSONL file. The writer
creates parent directories when needed and writes one JSON object per line.

JSONL alert files are local runtime artifacts and should not be committed when
they are generated under runtime or generated-data paths.

## Boundary

Implemented:

- typed alert event contract
- event validation
- local in-memory writer
- local JSONL writer
- deterministic threshold rules
- default Project 5 local alert rules
- local rule evaluation runner

Not implemented:

- Prometheus scraping
- Prometheus alert rule files
- Alertmanager configuration
- PostgreSQL alert-event persistence
- Slack notifications
- email notifications
- webhook delivery
- API endpoints for alert history
- alert acknowledgement or resolution workflows

## Failure behavior

The alert layer fails closed for malformed inputs:

- blank identifiers are rejected
- invalid severities and statuses are rejected
- naive datetimes are rejected
- non-finite numeric thresholds are rejected
- boolean numeric inputs are rejected
- invalid writer objects are rejected
- invalid rule and evaluation records are rejected


## Local alert evaluation script

`scripts/evaluate_alerts.py` provides a local operator entry point for
evaluating the default Project 5 alert rules.

The script reads the local vector index manifest, builds an index-age
observation, evaluates `DEFAULT_ALERT_RULES`, and prints a JSON summary. When
alerts trigger and the script is not running in dry-run mode, triggered alert
events are appended through `JsonlAlertEventWriter`.

Default paths:

| Purpose | Path |
| --- | --- |
| Vector index manifest | `data/generated/vector_index/manifest.json` |
| Local alert event output | `data/generated/alerts/alert_events.jsonl` |

Dry-run example:

    python scripts/evaluate_alerts.py --dry-run

Deterministic local example:

    python scripts/evaluate_alerts.py \
      --manifest-path data/generated/vector_index/manifest.json \
      --output-path data/generated/alerts/alert_events.jsonl \
      --observed-at 2026-06-19T14:00:00+00:00 \
      --dry-run

Non-dry-run mode writes JSONL alert events only when rules trigger. Files under
`data/generated/alerts/` are runtime artifacts and must not be committed.

The script remains local-only. It does not scrape Prometheus, write PostgreSQL
records, call Slack/email, send webhooks, or expose an API alert-history endpoint.

## Production direction

A future production path can add:

1. an observation collector that derives observations from API metrics, index
   status, embedding/indexing jobs, and RAG evaluation summaries;
2. a PostgreSQL-backed writer for `project5_metadata.alert_events`;
3. Prometheus alert rules for live metric-based alerting;
4. operator workflows for acknowledgement and resolution;
5. optional notification adapters.

These should remain optional and config-driven. Tests must continue to pass
without external services, paid APIs, cloud services, or running Prometheus.

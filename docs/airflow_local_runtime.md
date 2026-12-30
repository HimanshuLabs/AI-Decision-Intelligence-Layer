# AI-Decision-Intelligence-Layer Local Airflow Runtime

This repository uses Apache Airflow as a local orchestration layer for the RAG artifact pipeline.

This Airflow setup is local-first. It is intended to validate operator-driven orchestration on a developer machine without requiring cloud services, managed Airflow, paid APIs, or Dockerized Airflow.

## Scope

Implemented and validated locally:

* Airflow runtime isolated in `.venv-airflow`
* AI-Decision-Intelligence-Layer application runtime remains `.venv`
* Airflow UI/API bound to `127.0.0.1:8085`
* Real-time-personalization-pipeline Airflow port `8080` is not used by this repository
* DAG file: `dags/project5_local_rag_pipeline.py`
* DAG ID: `project5_local_rag_pipeline`
* DAG execution through both CLI trigger and Airflow UI trigger
* Pipeline artifact validation after DAG execution
* Clean runtime shutdown

Not implemented in the local Airflow runtime:

* Dockerized Airflow
* Kubernetes Airflow deployment
* cloud Airflow deployment
* production Airflow executor configuration
* remote metadata database

GitHub Actions DAG parse validation is implemented separately through the
`airflow-dag-parse` job in `.github/workflows/project5-validation.yml`.

## Runtime separation

This repository intentionally uses two Python environments:

```text
.venv          AI-Decision-Intelligence-Layer app/runtime/tests/pipeline scripts
.venv-airflow  Airflow CLI, API server, scheduler, DAG processor, triggerer
```

Airflow must not be installed into the AI-Decision-Intelligence-Layer app `.venv`.

AI-Decision-Intelligence-Layer app scripts must not be executed through `.venv-airflow`.

The DAG calls the AI-Decision-Intelligence-Layer app runtime through:

```text
.venv/bin/python scripts/run_local_pipeline.py --stage <stage>
```

This preserves dependency isolation and keeps pytest/Ruff validation independent from Airflow.

## Ports

AI-Decision-Intelligence-Layer local Airflow uses:

```text
Airflow UI/API: 127.0.0.1:8085
```

This repository must not bind Airflow to `8080` because the feature pipeline owns that port.

Confirmed runtime validation:

```text
8085 listening: yes
8080 listening: no
```

## Required Airflow runtime components

For the AI-Decision-Intelligence-Layer Airflow UI and DAG execution to work locally, start all four components:

```text
api-server
scheduler
dag-processor
triggerer
```

The Home page health indicators should show:

```text
MetaDatabase healthy
Scheduler healthy
Triggerer healthy
Dag Processor healthy
```
## Operator script path

The preferred operator path is to use the committed local runtime scripts:

```bash
scripts/start_airflow_local.sh
scripts/stop_airflow_local.sh
```

These scripts encode the validated AI-Decision-Intelligence-Layer runtime contract:

```text
Airflow UI/API uses 127.0.0.1:8085
this repository does not bind Airflow to 8080
api-server, scheduler, dag-processor, and triggerer start together
AIRFLOW__API__BASE_URL is set to http://127.0.0.1:8085
AIRFLOW__CORE__EXECUTION_API_SERVER_URL is set to http://127.0.0.1:8085/execution/
PID files are tracked under /tmp
shutdown removes AI-Decision-Intelligence-Layer Airflow processes
```

Use the manual commands below only for debugging or for understanding what the scripts execute.

## Required local Airflow environment

Use these environment variables before starting Airflow:

```bash
export AIRFLOW_HOME="$PWD/.airflow-local"
export AIRFLOW__CORE__DAGS_FOLDER="$PWD/dags"
export AIRFLOW__CORE__LOAD_EXAMPLES="False"
export AIRFLOW__LOGGING__LOGGING_LEVEL="INFO"
export AIRFLOW__CORE__SIMPLE_AUTH_MANAGER_USERS="admin:admin"
export AIRFLOW__API__BASE_URL="http://127.0.0.1:8085"
export AIRFLOW__CORE__EXECUTION_API_SERVER_URL="http://127.0.0.1:8085/execution/"
```

The execution API settings are required. Without them, task execution can try the wrong default API location and fail before the BashOperator command runs.

## Start command
Preferred command from the repository root:

```bash
scripts/start_airflow_local.sh
```

The start script drops inherited AIRFLOW__* variables, puts the project venv first on PATH and
prepares the metadata database with `airflow db migrate`, which a new machine needs once and
which changes nothing when the database is up to date.

Manual equivalent for debugging:

From the repository root:

```bash
export AIRFLOW_HOME="$PWD/.airflow-local"
export AIRFLOW__CORE__DAGS_FOLDER="$PWD/dags"
export AIRFLOW__CORE__LOAD_EXAMPLES="False"
export AIRFLOW__LOGGING__LOGGING_LEVEL="INFO"
export AIRFLOW__CORE__SIMPLE_AUTH_MANAGER_USERS="admin:admin"
export AIRFLOW__API__BASE_URL="http://127.0.0.1:8085"
export AIRFLOW__CORE__EXECUTION_API_SERVER_URL="http://127.0.0.1:8085/execution/"

.venv-airflow/bin/airflow db migrate

nohup .venv-airflow/bin/airflow scheduler > /tmp/project5-airflow-scheduler.log 2>&1 &
echo $! > /tmp/project5-airflow-scheduler.pid

nohup .venv-airflow/bin/airflow dag-processor > /tmp/project5-airflow-dag-processor.log 2>&1 &
echo $! > /tmp/project5-airflow-dag-processor.pid

nohup .venv-airflow/bin/airflow triggerer > /tmp/project5-airflow-triggerer.log 2>&1 &
echo $! > /tmp/project5-airflow-triggerer.pid

nohup .venv-airflow/bin/airflow api-server --host 127.0.0.1 --port 8085 > /tmp/project5-airflow-api.log 2>&1 &
echo $! > /tmp/project5-airflow-api.pid
```

Health check:

```bash
curl -sS http://127.0.0.1:8085/api/v2/monitor/health
```

Port check:

```bash
ss -ltnp | grep -E ':8085|:8080' || echo "No listener on 8085 or 8080"
```

## DAG task order

The DAG contains nine operator-facing stages:

```text
preflight_environment
extract_sources
generate_documents
validate_documents
chunk_documents
incremental_index
run_rag_evaluation
evaluate_alerts
emit_pipeline_status
```

`emit_pipeline_status` runs also when an earlier task failed, on what that task left behind,
and then fails itself, so the run stays failed.

This is intentionally coarse-grained. Airflow represents operational retry boundaries, not every internal AI-Decision-Intelligence-Layer Python module.

Each stage delegates to the existing local pipeline runner instead of duplicating business logic inside the DAG.

## Validated DAG run (2026-11-28)

On 2026-11-28 the nine-task DAG was triggered from the CLI with a named run id,
starting from an empty `data/generated`. All 9 of 9 tasks succeeded in the DAG's
order, in about 14 seconds:

```text
preflight_environment
extract_sources
generate_documents
validate_documents
chunk_documents
incremental_index
run_rag_evaluation
evaluate_alerts
emit_pipeline_status
```

After the run, `scripts/check_pipeline_status.py --pretty` returned:

```text
status: ok
artifact_count: 7
failed_required_artifact_count: 0
optional_warning_count: 1
```

The optional warning is `alert_events`, which is absent because no alert rule
fired on a fresh index. The new index held 2 documents, the sample.

The DAG runs every stage in sample mode, and its evaluation stage uses the
sample-corpus dataset. Against a `data/generated` that holds the scale index,
the case that expects no evidence finds anomaly records and fails. The DAG is
therefore run from an empty `data/generated`: set the live one aside first and
put it back after the run.

## Known failure and fix

A first manual DAG run failed before the AI-Decision-Intelligence-Layer BashOperator command executed.

Observed behavior:

```text
preflight_environment: failed
remaining tasks: upstream_failed
scheduler error: httpx.ConnectError: [Errno 111] Connection refused
```

Cause:

```text
Airflow execution API URL was not explicitly set for AI-Decision-Intelligence-Layer port 8085.
```

Fix:

```bash
export AIRFLOW__API__BASE_URL="http://127.0.0.1:8085"
export AIRFLOW__CORE__EXECUTION_API_SERVER_URL="http://127.0.0.1:8085/execution/"
```

After applying the fix, both CLI-triggered and UI-triggered DAG runs succeeded.

## Stop command
Preferred command from the repository root:

```bash
scripts/stop_airflow_local.sh
```

Manual equivalent for debugging:

Stop the AI-Decision-Intelligence-Layer local Airflow runtime with:

```bash
for f in \
  /tmp/project5-airflow-api.pid \
  /tmp/project5-airflow-scheduler.pid \
  /tmp/project5-airflow-dag-processor.pid \
  /tmp/project5-airflow-triggerer.pid
do
  if test -f "$f"; then
    pid="$(cat "$f")"
    echo "Stopping $f PID=$pid"
    kill "$pid" 2>/dev/null || true
    rm -f "$f"
  else
    echo "No pid file: $f"
  fi
done

sleep 5

ps -ef | grep "$PWD/.venv-airflow" | grep 'airflow' | grep -v grep || echo "No AI-Decision-Intelligence-Layer Airflow processes found."
ss -ltnp | grep -E ':8085|:8080' || echo "No listener on 8085 or 8080"
```

Expected clean shutdown:

```text
No AI-Decision-Intelligence-Layer Airflow processes found.
No listener on 8085 or 8080.
```

## Validation status

Confirmed local validation:

```text
Airflow UI visible on 127.0.0.1:8085
project5_local_rag_pipeline visible in UI
CLI DAG run succeeded (2026-11-28, nine-task DAG)
UI DAG run succeeded (2026-06-19, ten-task DAG, before embed_chunks was removed)
9 of 9 tasks succeeded
pipeline artifact status remained ok
runtime stopped cleanly
git status remained clean
```

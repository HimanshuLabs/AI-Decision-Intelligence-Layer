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

The start script drops inherited AIRFLOW__* variables and puts the project venv first on PATH.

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

This is intentionally coarse-grained. Airflow represents operational retry boundaries, not every internal AI-Decision-Intelligence-Layer Python module.

Each stage delegates to the existing local pipeline runner instead of duplicating business logic inside the DAG.

## Validated DAG runs

The runs and artifact checks recorded below predate the removal of the `embed_chunks` task and will be recorded again with the nine-task DAG.

CLI-triggered run:

```text
DAG state: success
TASK_COUNT=10
SUCCESS_TASK_COUNT=10
```

UI-triggered run:

```text
run_id: manual__2026-06-19T17:55:48.552396+00:00
state: success
TASK_COUNT=10
SUCCESS_TASK_COUNT=10
```

Successful task states were confirmed for:

```text
preflight_environment
extract_sources
generate_documents
validate_documents
chunk_documents
embed_chunks
incremental_index
run_rag_evaluation
evaluate_alerts
emit_pipeline_status
```

## Artifact validation after UI run

After the UI-triggered run, `scripts/check_pipeline_status.py --pretty` returned:

```text
status: ok
artifact_count: 8
required_artifact_count: 7
failed_required_artifact_count: 0
optional_warning_count: 0
```

Validated artifacts:

```text
source_extracts
documents
validated_documents
chunks
embeddings
vector_index
watermarks
alert_events
```

The vector index remained valid:

```text
backend_name: local_numpy
collection_name: project5_local
dimension: 64
document_count: 2
vector_count: 2
index_version: local-index-v001
```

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
CLI DAG run succeeded
UI DAG run succeeded
10 of 10 tasks succeeded
pipeline artifact status remained ok
runtime stopped cleanly
git status remained clean
```

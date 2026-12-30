#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="${PROJECT5_REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
AIRFLOW_HOST="${PROJECT5_AIRFLOW_HOST:-127.0.0.1}"
AIRFLOW_PORT="${PROJECT5_AIRFLOW_PORT:-8085}"
AIRFLOW_BASE_URL="http://${AIRFLOW_HOST}:${AIRFLOW_PORT}"
AIRFLOW_EXECUTION_URL="${AIRFLOW_BASE_URL}/execution/"
AIRFLOW_HOME_DIR="${REPO_ROOT}/.airflow-local"
DAGS_FOLDER="${REPO_ROOT}/dags"
AIRFLOW_BIN="${REPO_ROOT}/.venv-airflow/bin/airflow"
LOG_DIR="${PROJECT5_AIRFLOW_LOG_DIR:-/tmp}"

API_PID_FILE="/tmp/project5-airflow-api.pid"
SCHEDULER_PID_FILE="/tmp/project5-airflow-scheduler.pid"
DAG_PROCESSOR_PID_FILE="/tmp/project5-airflow-dag-processor.pid"
TRIGGERER_PID_FILE="/tmp/project5-airflow-triggerer.pid"

API_LOG="${LOG_DIR}/project5-airflow-api.log"
SCHEDULER_LOG="${LOG_DIR}/project5-airflow-scheduler.log"
DAG_PROCESSOR_LOG="${LOG_DIR}/project5-airflow-dag-processor.log"
TRIGGERER_LOG="${LOG_DIR}/project5-airflow-triggerer.log"
HEALTH_JSON="${LOG_DIR}/project5-airflow-health.json"

if [[ "${AIRFLOW_PORT}" != "8085" ]]; then
  echo "ERROR: AI-Decision-Intelligence-Layer Airflow must use port 8085, got ${AIRFLOW_PORT}." >&2
  exit 1
fi

if [[ ! -x "${AIRFLOW_BIN}" ]]; then
  echo "ERROR: Airflow runtime not found at ${AIRFLOW_BIN}." >&2
  echo "Expected isolated runtime: .venv-airflow" >&2
  exit 1
fi

if [[ ! -d "${DAGS_FOLDER}" ]]; then
  echo "ERROR: DAG folder not found: ${DAGS_FOLDER}" >&2
  exit 1
fi

if [[ ! -f "${DAGS_FOLDER}/project5_local_rag_pipeline.py" ]]; then
  echo "ERROR: AI-Decision-Intelligence-Layer DAG file not found." >&2
  exit 1
fi

if ss -ltn | grep -Eq "${AIRFLOW_HOST}:${AIRFLOW_PORT}\b"; then
  echo "ERROR: port ${AIRFLOW_PORT} is already listening. Stop existing runtime first." >&2
  exit 1
fi

if ss -ltn | grep -Eq ":8080\b"; then
  echo "INFO: port 8080 has a listener. AI-Decision-Intelligence-Layer will not use it."
fi

# Drop every inherited AIRFLOW__* setting, so only the ones below apply.
while IFS= read -r name; do
  unset "${name}"
done < <(compgen -e | grep '^AIRFLOW__' || true)

# The project venv comes first on PATH.
export PATH="${REPO_ROOT}/.venv/bin:${PATH}"

export AIRFLOW_HOME="${AIRFLOW_HOME_DIR}"
export AIRFLOW__CORE__DAGS_FOLDER="${DAGS_FOLDER}"
export AIRFLOW__CORE__LOAD_EXAMPLES="False"
export AIRFLOW__LOGGING__LOGGING_LEVEL="INFO"
export AIRFLOW__CORE__SIMPLE_AUTH_MANAGER_USERS="admin:admin"
export AIRFLOW__API__BASE_URL="${AIRFLOW_BASE_URL}"
export AIRFLOW__CORE__EXECUTION_API_SERVER_URL="${AIRFLOW_EXECUTION_URL}"

echo "Starting AI-Decision-Intelligence-Layer Airflow local runtime"
echo "REPO_ROOT=${REPO_ROOT}"
echo "AIRFLOW_HOME=${AIRFLOW_HOME}"
echo "DAGS_FOLDER=${AIRFLOW__CORE__DAGS_FOLDER}"
echo "AIRFLOW_API=${AIRFLOW__API__BASE_URL}"
echo "AIRFLOW_EXECUTION_API=${AIRFLOW__CORE__EXECUTION_API_SERVER_URL}"

# Creates the metadata database on a new machine; an existing one is left as it is
# or brought to the version of the installed Airflow.
MIGRATE_LOG="${LOG_DIR}/project5-airflow-db-migrate.log"
if ! "${AIRFLOW_BIN}" db migrate > "${MIGRATE_LOG}" 2>&1; then
  echo "ERROR: the Airflow metadata database could not be prepared." >&2
  tail -20 "${MIGRATE_LOG}" >&2 || true
  exit 1
fi

setsid nohup "${AIRFLOW_BIN}" scheduler > "${SCHEDULER_LOG}" 2>&1 &
echo $! > "${SCHEDULER_PID_FILE}"
echo "SCHEDULER_PID=$(cat "${SCHEDULER_PID_FILE}")"

setsid nohup "${AIRFLOW_BIN}" dag-processor > "${DAG_PROCESSOR_LOG}" 2>&1 &
echo $! > "${DAG_PROCESSOR_PID_FILE}"
echo "DAG_PROCESSOR_PID=$(cat "${DAG_PROCESSOR_PID_FILE}")"

setsid nohup "${AIRFLOW_BIN}" triggerer > "${TRIGGERER_LOG}" 2>&1 &
echo $! > "${TRIGGERER_PID_FILE}"
echo "TRIGGERER_PID=$(cat "${TRIGGERER_PID_FILE}")"

setsid nohup "${AIRFLOW_BIN}" api-server --host "${AIRFLOW_HOST}" --port "${AIRFLOW_PORT}" > "${API_LOG}" 2>&1 &
echo $! > "${API_PID_FILE}"
echo "API_PID=$(cat "${API_PID_FILE}")"

echo "Waiting for healthy Airflow components on ${AIRFLOW_BASE_URL}"

HEALTHY=0
for _ in $(seq 1 60); do
  if curl -fsS "${AIRFLOW_BASE_URL}/api/v2/monitor/health" > "${HEALTH_JSON}" 2>/dev/null; then
    if "${REPO_ROOT}/.venv-airflow/bin/python" -c 'import json, sys; data=json.load(open(sys.argv[1])); required=("metadatabase","scheduler","triggerer","dag_processor"); bad=[name for name in required if data.get(name,{}).get("status")!="healthy"]; print(data); sys.exit(1 if bad else 0)' "${HEALTH_JSON}"; then
      HEALTHY=1
      break
    fi
  fi
  sleep 2
done

if [[ "${HEALTHY}" != "1" ]]; then
  echo "ERROR: AI-Decision-Intelligence-Layer Airflow did not become healthy." >&2
  echo "API log tail:" >&2
  tail -80 "${API_LOG}" >&2 || true
  echo "Scheduler log tail:" >&2
  tail -80 "${SCHEDULER_LOG}" >&2 || true
  exit 1
fi

echo "AI-Decision-Intelligence-Layer Airflow is healthy."

echo "Port status:"
ss -ltnp | grep -E ":${AIRFLOW_PORT}|:8080" || true

echo "Open UI:"
echo "${AIRFLOW_BASE_URL}/dags"

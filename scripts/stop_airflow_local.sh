#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="${PROJECT5_REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

PID_FILES=(
  "/tmp/project5-airflow-api.pid"
  "/tmp/project5-airflow-scheduler.pid"
  "/tmp/project5-airflow-dag-processor.pid"
  "/tmp/project5-airflow-triggerer.pid"
)

echo "Stopping AI-Decision-Intelligence-Layer Airflow local runtime"

for pid_file in "${PID_FILES[@]}"; do
  if [[ -f "${pid_file}" ]]; then
    pid="$(cat "${pid_file}")"
    echo "Stopping ${pid_file} PID=${pid}"
    kill "${pid}" 2>/dev/null || true
    rm -f "${pid_file}"
  else
    echo "No pid file: ${pid_file}"
  fi
done

sleep 5

# The path is on awk's own command line too, so awk leaves itself out.
remaining_pids="$(
  ps -eo pid=,args= \
    | awk -v root="${REPO_ROOT}/.venv-airflow" 'index($0, root) && $2 !~ /(^|\/)[a-z]*awk$/ {print $1}'
)"

if [[ -n "${remaining_pids}" ]]; then
  echo "Stopping remaining AI-Decision-Intelligence-Layer Airflow processes: ${remaining_pids}"
  kill ${remaining_pids} 2>/dev/null || true
  sleep 2
fi

echo "Remaining AI-Decision-Intelligence-Layer Airflow processes:"
ps -ef | grep "${REPO_ROOT}/.venv-airflow" | grep 'airflow' | grep -v grep \
  || echo "No AI-Decision-Intelligence-Layer Airflow processes found."

echo "Port check after stop:"
ss -ltnp | grep -E ':8085|:8080' || echo "No listener on 8085 or 8080"

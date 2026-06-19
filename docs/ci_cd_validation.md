# CI/CD validation

Project 5 uses GitHub Actions to validate the local-first AI Decision Intelligence Layer before changes enter `main`.

The workflow is defined in:

```text
.github/workflows/project5-validation.yml
```

## Workflow triggers

The workflow runs on:

- pushes to `main`
- pull requests
- manual `workflow_dispatch`

## Jobs

### Repository guard

The repository guard fails if tracked files include generated artifacts, cache files, virtual environments, local Airflow runtime state, local databases, vector index files, or local environment files.

Blocked examples include:

- `.venv/`
- `.venv-airflow/`
- `.airflow-local/`
- `.env`
- `data/generated/` except `data/generated/.gitkeep`
- `logs/` except `logs/.gitkeep`
- `__pycache__/`
- `.pytest_cache/`
- `.ruff_cache/`
- `airflow.db`
- SQLite/database files
- vector index artifacts such as `.npy`

The guard also scans tracked source files for obvious secret-looking values. The workflow file and its contract test are excluded from that scan because they intentionally contain the secret-pattern strings used by the guard.

### App validation

The app validation job installs Project 5 application and development dependencies, then runs:

```bash
python -m pytest -q
python -m ruff check .
```

This validates the local-first application, retrieval stack, API tests, answer tests, Prometheus metrics tests, RAG evaluation tests, and documentation contract tests.

### Docker build

The Docker job validates the API compose file and builds the Project 5 API image:

```bash
docker compose -f docker-compose.api.yml config
docker build -t project5-rag-api:ci .
```

This proves the API image can be built in CI. It does not start the API service and does not require generated local vector artifacts.

### Airflow DAG parse

The Airflow DAG parse job installs Apache Airflow only inside the dedicated DAG parse job. Airflow is not part of the main Project 5 application dependency set.

The DAG parse validation uses `DagBag` to import the local Project 5 DAG and assert that the expected DAG and task IDs are present.

The workflow reads the parsed DAG from the in-memory DAG bag with `dagbag.dags.get(...)`. It does not require a running Airflow UI or an initialized Airflow metadata database.

## What CI intentionally does not require

CI does not require:

- Ollama
- OpenAI
- Anthropic
- Pinecone
- Databricks
- live PostgreSQL
- live Prometheus
- live Grafana
- Airflow webserver
- Airflow scheduler
- generated JSONL artifacts
- generated vector index artifacts

The default answer tests use the mock LLM provider. Optional Ollama support is local-only and is not required for CI.

## Local validation equivalent

Before committing CI workflow changes, run:

```bash
python -m pytest tests/test_ci_workflow_contract.py -q -W error
python -m pytest -q
python -m ruff check .
docker compose -f docker-compose.api.yml config
docker build -t project5-rag-api:ci .
```

For local Airflow DAG parse validation, use the isolated Airflow runtime when it exists:

```bash
.venv-airflow/bin/python - <<'PY'
from pathlib import Path
from airflow.dag_processing.dagbag import DagBag

dagbag = DagBag(dag_folder=str(Path("dags").resolve()), include_examples=False)
assert not dagbag.import_errors, dagbag.import_errors

dag = dagbag.dags.get("project5_local_rag_pipeline")
assert dag is not None, "project5_local_rag_pipeline missing"
PY
```

## Current limitation

This workflow validates local build correctness. It does not deploy Project 5, push images to a registry, publish artifacts, run Kubernetes, or promote changes to any environment.

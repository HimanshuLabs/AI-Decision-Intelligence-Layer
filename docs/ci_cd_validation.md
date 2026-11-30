# CI/CD validation

AI-Decision-Intelligence-Layer uses GitHub Actions to validate the local-first AI Decision Intelligence Layer before changes enter `main`.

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

The guard also runs `scripts/check_secret_patterns.py` over every tracked file, including Markdown. It flags literal values assigned to password, secret, token, and API-key names, credentials inside URLs, private-key headers, and common token formats. It prints the file, line, and key name, never the value. `tests/test_secret_guard.py` runs the same script. Only that test file is excluded, because it holds the sample lines.

### App validation

The app validation job installs AI-Decision-Intelligence-Layer application and development dependencies, then runs:

```bash
python -m pytest -q
python -m ruff check .
```

This validates the local-first application, retrieval stack, API tests, answer tests, Prometheus metrics tests, RAG evaluation tests, and documentation contract tests.

The job installs with `--constraint constraints.txt`, so the runtime dependencies install at the same versions as in the image; to move a version, change it there, rebuild and run the checks.

### Docker build

The Docker job validates the API compose file and builds the AI-Decision-Intelligence-Layer API image:

```bash
docker compose -f docker-compose.api.yml config
docker build -t project5-rag-api:ci .
```

This proves the API image can be built in CI. It does not start the API service and does not require generated local vector artifacts.

### Airflow DAG parse

The Airflow DAG parse job installs Apache Airflow only inside the dedicated DAG parse job. Airflow is not part of the main AI-Decision-Intelligence-Layer application dependency set.

The DAG parse validation uses `DagBag` to import the local AI-Decision-Intelligence-Layer DAG and assert that the expected DAG and task IDs are present.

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

## Running tests locally

The documented way to run the AI-Decision-Intelligence-Layer test suite and Ruff locally is inside a
disposable `python:3.14-slim` container, matching the CI Python version. Do not run Python or pip on the host.

From the repository root:

```bash
docker run --rm -v "$PWD":/src:ro python:3.14-slim sh -c 'mkdir /w && tar -C /src --exclude=./.venv --exclude=./.git --exclude=./data/generated --exclude=./.venv-airflow --exclude=./.airflow-local -cf - . | tar -C /w -xf - && cd /w && pip install -q pip==25.3 && pip install -q -e ".[dev]" --constraint constraints.txt && python -m pytest -q -p no:cacheprovider && python -m ruff check .'
```

The recipe:

- mounts the repository read-only and copies it into the container, so no
  caches, egg-info, or generated files are written back to the working tree
- excludes `.venv/`, `.git/`, `data/generated/`, `.venv-airflow/` and `.airflow-local/`; the test suite does not
  need generated artifacts
- uses the default Docker bridge network, so host services on `127.0.0.1`
  (including the PostgreSQL ports of the upstream repositories) are not reachable from tests
- does not change CI; GitHub Actions still runs the commands below directly on
  its runner

To run a subset, replace `python -m pytest -q -p no:cacheprovider` with, for
example, `python -m pytest -q -p no:cacheprovider tests/test_project4_adapter.py`.

## Local validation equivalent

Before committing CI workflow changes, run the following. Run the `python -m`
commands through the container recipe above, not on the host:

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

This workflow validates local build correctness. It does not deploy AI-Decision-Intelligence-Layer, push images to a registry, publish artifacts, run Kubernetes, or promote changes to any environment.

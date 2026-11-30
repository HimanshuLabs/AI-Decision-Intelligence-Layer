# Local API Docker runtime

AI-Decision-Intelligence-Layer provides a local Docker runtime for the FastAPI retrieval and grounded
answer API.

This runtime is intentionally API-only. It is not a full platform deployment.

## Implemented

Implemented locally:

- Dockerfile for the AI-Decision-Intelligence-Layer FastAPI retrieval API.
- .dockerignore for excluding local runtime state from the image build context.
- docker-compose.api.yml for running the API on 127.0.0.1:8005.
- Read-only bind mounts for ./data/generated/vector_index and ./data/generated/state.
- Runtime packaging for scripts/search_vector_index.py.
- Runtime packaging for config/prompts.yaml.
- Mock LLM provider support inside the container.
- Prometheus metrics endpoint at /metrics.

## Not implemented

Not implemented in this Docker runtime:

- Airflow containerization.
- PostgreSQL containerization.
- Ollama containerization.
- Prometheus or Grafana containerization in the API compose file.
- pgvector or external vector database deployment.
- Cloud deployment.
- Kubernetes deployment.
- Production-grade auth, TLS, or network policy.

The local observability stack remains separate from this API compose file.
The local Airflow runtime also remains separate and continues to use the
isolated .venv-airflow workflow.

## Runtime architecture

The API image contains only the runtime files required by the API:

- README.md
- pyproject.toml
- constraints.txt
- src/
- scripts/search_vector_index.py
- config/prompts.yaml

Generated retrieval artifacts are not baked into the image.

The generated vector index and watermark state are mounted at runtime:

- Vector-index host path: ./data/generated/vector_index
- Vector-index container path: /app/data/generated/vector_index
- Watermark-state host path: ./data/generated/state
- Watermark-state container path: /app/data/generated/state
- Mount mode: read-only

This keeps generated artifacts outside Git and outside the image while allowing
/retrieve and /answer to use the local NumPy vector index. It also allows
/index/summary to expose safe aggregate freshness metadata for /console without
returning local paths, raw vectors, prompts, or generated artifact payloads.

## Ports

The API compose file binds only the AI-Decision-Intelligence-Layer API port:

- 127.0.0.1:8005 to container port 8005

It does not bind AI-Decision-Intelligence-Layer Airflow, Prometheus, Grafana, or PostgreSQL ports.

Reserved AI-Decision-Intelligence-Layer local ports:

| Service | Port |
| --- | ---: |
| FastAPI / RAG API | 8005 |
| Airflow UI | 8085 |
| Prometheus | 9095 |
| Grafana | 3005 |
| AI-Decision-Intelligence-Layer PostgreSQL reservation; not used by this API Docker runtime | 5436 |

Only 8005 is used by docker-compose.api.yml.

## Build

From the repository root:

    docker compose -f docker-compose.api.yml build --build-arg REVISION="$(git rev-parse --short HEAD)" api

Expected result:

    Image project5-rag-api:local Built

The build context should remain small because .dockerignore excludes virtual
environments, generated artifacts, Airflow runtime state, caches, logs, and
environment files.

The image installs its dependencies with `--constraint constraints.txt`, so a rebuild installs the same versions; to move a version, change it there, rebuild and run the checks.

## Run

Start the API container. Compose builds the image when it does not exist yet;
after a change to `src/`, `scripts/search_vector_index.py`, `config/prompts.yaml`,
`pyproject.toml`, `constraints.txt` or `README.md`, build it again first (above). The index is not
in the image, so a new index needs only a restart (`up -d --force-recreate api`).

    docker compose -f docker-compose.api.yml up -d api

Check container status:

    docker compose -f docker-compose.api.yml ps

Expected service:

    project5-rag-api-local
    project5-rag-api:local
    127.0.0.1:8005->8005/tcp

Open the API docs locally:

    http://127.0.0.1:8005/docs

Open the Decision Intelligence Console:

    http://127.0.0.1:8005/console

## Smoke checks

`jq` only formats the JSON; drop it to see the raw body.

Health:

    curl -fsS http://127.0.0.1:8005/health | jq .

Index status:

    curl -fsS http://127.0.0.1:8005/index/status | jq .

Safe index summary:

    curl -fsS http://127.0.0.1:8005/index/summary | jq .

Metrics:

    curl -fsS http://127.0.0.1:8005/metrics | head -60

Retrieval:

    curl -fsS -X POST http://127.0.0.1:8005/retrieve \
      -H 'Content-Type: application/json' \
      -d '{
        "query": "Real-time-personalization-pipeline streaming event add to cart",
        "mode": "hybrid",
        "top_k": 2,
        "filters": {
          "source_project": "project1"
        }
      }' | jq .

Grounded answer with the mock provider:

    curl -fsS -X POST http://127.0.0.1:8005/answer \
      -H 'Content-Type: application/json' \
      -d '{
        "query": "What Real-time-personalization-pipeline event evidence is available?",
        "mode": "hybrid",
        "top_k": 2,
        "llm_provider": "mock"
      }' | jq .

Expected behavior:

- /health returns status=ok.
- /console returns the Decision Intelligence Console HTML.
- /index/status returns document_count > 0 when the vector index exists.
- /index/summary returns safe index, embedding, and watermark metadata.
- /retrieve returns evidence records and citations.
- /answer performs retrieval first and then uses provider_name=mock.
- /metrics exposes Prometheus text metrics.

## Shutdown

Stop and remove the API container and network. If the observability stack is
running, stop it first; it is attached to this network.

    docker compose -f docker-compose.api.yml down

Confirm port release:

    ss -ltnp | grep -E ':8005 ' || echo "Port 8005 released."

## Failure modes

### Missing vector index

If data/generated/vector_index is missing, `GET /ready` answers 503 with reason
`index_missing`, `/index/status` reports status `empty`, and a search fails. An
index with no documents gives reason `index_empty`.

Build the index with the local pipeline (`docs/operations_runbook.md`) and start
the container again.

### Missing scripts/search_vector_index.py

The /retrieve endpoint depends on scripts/search_vector_index.py. The Dockerfile
copies only this script, not the whole `scripts/` directory, to avoid packaging
Airflow and operations scripts into the API image.

### Missing config/prompts.yaml

The /answer endpoint depends on config/prompts.yaml. The Dockerfile copies only
config/prompts.yaml, not the whole config directory.

### Ollama provider

The compose file does not start Ollama.

The API container of this compose file cannot reach Ollama. Ollama listens on
the loopback address of the host only, and `PROJECT5_OLLAMA_BASE_URL` accepts
loopback hosts only; inside the container a loopback address is the container
itself. Under compose, use the mock provider. It is the validated container
path.

To use the ollama provider, run the API in one of these two ways:

- on the host, bound to `127.0.0.1`;
- on the host network, bound to `127.0.0.1`.

Either way the API reaches Ollama at the default address. This compose file
does neither. Never bind the API beyond `127.0.0.1` to make this work, and never
make Ollama listen on another address or forward its port to a container
network.

## Validation

The Docker runtime is validated by tests for:

- .dockerignore poison prevention.
- Dockerfile API entrypoint and scoped runtime files.
- Compose API service, port binding, read-only index and watermark-state mounts, and hardening.
- Documentation truth checks.

Run:

    python -m pytest tests/test_docker_files.py tests/test_docker_compose_api.py tests/test_docker_api_docs.py -q -W error
    python -m pytest -q
    python -m ruff check .
    docker compose -f docker-compose.api.yml config
    docker compose -f docker-compose.api.yml build api

The latest live validation proved:

- /health returned 200 OK.
- /docs returned 200 OK.
- /console returned 200 OK.
- /index/status returned document_count=2.
- /index/summary returned safe metadata with one high watermark.
- /retrieve returned 200 OK.
- /answer returned 200 OK with provider_name=mock.
- Metrics included retrieval, answer, and mock-provider counters.
- The container shut down cleanly.
- Port 8005 was released.

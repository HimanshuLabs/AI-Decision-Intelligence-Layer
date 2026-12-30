# Local Kubernetes runtime

AI-Decision-Intelligence-Layer includes an optional local Kubernetes validation path using kind.

This is a local development and validation runtime. It is not a cloud deployment or
a production Kubernetes platform.

## Implemented locally

The validated local runtime includes:

- A kind cluster named `project5-local`.
- Kubernetes context `kind-project5-local`.
- Kustomize base manifests under `k8s/base`.
- Namespace `project5-ai`.
- API ConfigMap `project5-api-config`.
- Deployment `project5-rag-api` with one replica.
- ClusterIP Service `project5-rag-api` on port `8005`.
- Local image `project5-rag-api:local` loaded directly into the kind node.
- `imagePullPolicy: Never` so the local validation does not require a registry.
- Readiness and liveness probes against `/health`.
- Read-only application filesystem with writable `/tmp` supplied by `emptyDir`.
- No `hostPath`, Ingress, HPA, Airflow, PostgreSQL, or vector database dependency
  in the portable base manifests.

The base manifests are intentionally index-free. Without a mounted index,
`GET /index/status` reports an empty local index state instead of claiming that
retrieval data exists. The readiness probe uses `/health` because the base
manifests carry no index; `GET /ready` is the check that includes the index, and
the probe should move to it once a deployment mounts one.

## Local-only vector-index overlay

For local kind validation only, ignored generated vector-index artifacts may be
loaded into the live cluster as a transient ConfigMap:

```text
data/generated/vector_index/
  manifest.json
  documents.jsonl
  vectors.npy
  term_statistics.json   (when the manifest names it)
```

The transient ConfigMap is named project5-vector-index-local and is mounted
read-only at:

```text
/app/data/generated/vector_index
```

The ConfigMap must hold every file the manifest names. An index whose manifest
names `term_statistics.json` and that is mounted without it is refused as
inconsistent, like an index without its vectors file.

This overlay is not part of k8s/base, is not committed, and must not be treated
as a production artifact-distribution design.

The generated index files remain ignored by Git under data/generated/.

The transient ConfigMap route fits the two-record sample index only. A ConfigMap
is limited to 1 MiB; the scale index is about 8 MB, and documents.jsonl alone is
about 6 MB. For the scale index the index files and the state directory are
copied into the kind node (`docker cp` to a directory named after the documents
hash) and mounted read-only through `hostPath` volumes, by a local kustomize
overlay that is kept outside the repository and never committed. That overlay
also moves the readiness probe to `/ready`; k8s/base keeps `/health` because it
carries no index.

## Validated API behavior

On 2026-12-01 the pod ran the image built at commit 5bc5953, with its
dependencies installed at the versions of `constraints.txt`, and the
4,794-document index of 2026-12-01 mounted read-only. The code in the pod and
the mounted index files were checked against the commit and the live index. The
pod ran as uid 10001 with a read-only root filesystem, readiness on `/ready` and
0 restarts. Through a port-forward on 127.0.0.1:8006, `/ready` returned 200,
`/index/summary` reported 4,794 documents, a mock answer returned `ok`, and
`scripts/smoke_api.py` passed all five checks. The same check passed on
2026-11-30 with the 3,359-document index of that day.

The earlier sample check used the two-record sample index. Using a temporary
local port-forward from 127.0.0.1:8006 to the ClusterIP Service, the following
behavior was validated:

- GET /health returned 200.
- GET /metrics returned Prometheus text format.
- GET /index/status returned 200.
- With the local-only index overlay, /index/status reported two indexed
  documents using the local NumPy backend.
- POST /retrieve returned Real-time-personalization-pipeline evidence chunks with source metadata,
  chunk lineage, citations, scores, and reranking diagnostics.
- POST /answer returned 200 with the deterministic mock provider after
  retrieval and grounding validation.
- Prometheus metrics recorded retrieval requests, answer requests, retrieval
  latency, answer-generation latency, and mock-provider selection.

This API's port on the platform is 8005; to repeat the check, forward to
127.0.0.1:8006 so the check does not collide with the compose API on 8005.

Pod restarts recorded with reason Unknown are restarts of the kind node at boot,
not application crashes.

The mock provider validates retrieval-to-generation wiring and grounding
contracts. It is a deterministic test double, not evidence of production-quality
answer generation.

## Local validation workflow

Build and load the API image:

```bash
docker compose -f docker-compose.api.yml build api
kind load docker-image project5-rag-api:local --name project5-local
```

Render the portable manifest base:

```bash
kubectl kustomize k8s/base
```

Apply the portable base:

```bash
kubectl apply --context kind-project5-local -k k8s/base
kubectl rollout status \
  --context kind-project5-local \
  --namespace project5-ai \
  deployment/project5-rag-api \
  --timeout=150s
```

The local-only index overlay is intentionally created from ignored local files.
Do not add generated index content to Git, the portable base manifests, or the
container image.

## Optional Ollama container

The answer providers are `extractive` (the console's default: it quotes the
record fields that answer, no model), `mock` and `ollama`. The API accepts an
Ollama address on loopback only, so in Kubernetes Ollama runs as a second
container of the API pod, not as a service of its own. The optional component
`k8s/components/ollama-sidecar` adds it; the base manifests stay without it.

Build the image (Ollama with `llama3.2:3b` built in; the model files are copied
from a local Ollama and each is checked against its sha256) and load it:

```bash
scripts/build_ollama_image.sh
kind load docker-image project5-ollama:llama3.2-3b --name project5-local
```

Then add the component to the overlay that is applied:

```yaml
components:
  - <path to the repository>/k8s/components/ollama-sidecar
```

The container listens on 127.0.0.1:11434 inside the pod (the API's default
address), runs as uid 10001 on a read-only root filesystem, and writes only to
two `emptyDir` folders. It requests 1 CPU and 3 GiB and is limited to 4 CPUs and
5 GiB; the API container keeps its own bounds. It answers one request at a
time with one model loaded (`OLLAMA_NUM_PARALLEL=1`,
`OLLAMA_MAX_LOADED_MODELS=1`): without that, Ollama reserved working memory
for several requests and was killed at the 5 GiB limit (3 times in a run of
the 90-question bank on 2026-12-02). Its model runner also keeps past prompts
in memory, up to 8192 MiB by default, which outgrows the limit after enough
different questions; `LLAMA_ARG_CACHE_RAM=0` turns that cache off (the runner
held 4.9 GiB after 21 questions without it). It has a liveness probe and no
readiness probe, so an Ollama that runs and answers slowly or not at all does
not take the API out of service: an Ollama answer is then refused with
`provider_unavailable` and the other providers keep answering. While the
container itself is down, for instance during a restart by its liveness probe,
Kubernetes counts the whole pod as not ready, and the service sends the API no
requests until it runs again. That is how Kubernetes defines a ready pod; it was
not tried on this cluster.

The image is 12.3 GB, most of it GPU libraries of the base image that a
kind node cannot use. On CPU only, with 4 CPUs, a run of 21 questions on
2026-12-02 took a median of 31 seconds per answer (at most 54), against 2 to
4 seconds for the extractive answer; the provider stops a call at 120 seconds.

## Not implemented

The following are not implemented by this local runtime:

- Cloud Kubernetes deployment.
- Container image registry publishing.
- Ingress, public networking, TLS, or DNS.
- Horizontal Pod Autoscaling.
- PersistentVolume-backed vector-index storage.
- Managed vector database or pgvector.
- Production artifact-distribution or index-refresh workflow.
- Kubernetes Secrets, external secret management, or enterprise authentication.
- NetworkPolicy, workload identity, or production RBAC design.
- Production observability stack deployment inside Kubernetes.
- Production LLM quality evaluation or real-provider reliability validation.

## Cleanup

Delete local AI-Decision-Intelligence-Layer resources:

```bash
kubectl delete --context kind-project5-local -k k8s/base
```

Delete the local kind cluster when it is no longer needed:

```bash
kind delete cluster --name project5-local
```

These cleanup commands affect only the local kind runtime.

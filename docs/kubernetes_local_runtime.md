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

On 2026-11-30 the pod ran the image built at commit 5d6d39b, whose application
code equals that of commit 742053b (only `README.md` differs), with the
3,359-document index of 2026-11-30 mounted read-only. The code in the pod and
the mounted index files were checked against the commit and the live index. The
pod ran as uid 10001 with a read-only root filesystem, readiness on `/ready` and
0 restarts. Through a port-forward on 127.0.0.1:8006, `/ready` returned 200,
`/index/summary` reported 3,359 documents, a mock answer returned `ok`, and
`scripts/smoke_api.py` passed all five checks. The same check passed on
2026-11-28 with the 3,271-document index of that day.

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

#!/usr/bin/env bash
# Build the local image project5-ollama:llama3.2-3b: ollama/ollama with llama3.2:3b built in,
# for the optional second container of the API pod (k8s/components/ollama-sidecar).
#
#   scripts/build_ollama_image.sh [MODELS_DIR]
#
# MODELS_DIR is the models folder of a local Ollama that has llama3.2:3b
# (default: /usr/share/ollama/.ollama/models, the folder of the Linux service).
# The manifest and the files it names are copied into a temporary build folder
# and each file is checked against the sha256 in its name. Nothing is downloaded
# but the base image ollama/ollama:$OLLAMA_VERSION (default 0.30.10).
set -euo pipefail

MODELS="${1:-/usr/share/ollama/.ollama/models}"
VERSION="${OLLAMA_VERSION:-0.30.10}"
TAG="project5-ollama:llama3.2-3b"
MANIFEST="manifests/registry.ollama.ai/library/llama3.2/3b"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

[ -r "$MODELS/$MANIFEST" ] || { echo "no llama3.2:3b manifest in $MODELS" >&2; exit 1; }

CONTEXT="$(mktemp -d)"
trap 'rm -rf "$CONTEXT"' EXIT
mkdir -p "$CONTEXT/models/$(dirname "$MANIFEST")" "$CONTEXT/models/blobs"
cp "$MODELS/$MANIFEST" "$CONTEXT/models/$MANIFEST"

DIGESTS="$(python3 -c 'import json, sys
m = json.load(open(sys.argv[1]))
print("\n".join([m["config"]["digest"]] + [layer["digest"] for layer in m["layers"]]))' "$CONTEXT/models/$MANIFEST")"
for digest in $DIGESTS; do
  name="sha256-${digest#sha256:}"
  cp "$MODELS/blobs/$name" "$CONTEXT/models/blobs/$name"
  actual="sha256-$(sha256sum "$CONTEXT/models/blobs/$name" | cut -d' ' -f1)"
  [ "$actual" = "$name" ] || { echo "sha256 mismatch: $name" >&2; exit 1; }
done
chmod -R a+rX "$CONTEXT/models"
cp "$ROOT/docker/ollama/Dockerfile" "$CONTEXT/Dockerfile"

docker build \
  --build-arg OLLAMA_VERSION="$VERSION" \
  --label org.opencontainers.image.title=project5-ollama \
  --label project5.model=llama3.2:3b \
  --label project5.model.manifest-sha256="$(sha256sum "$CONTEXT/models/$MANIFEST" | cut -d' ' -f1)" \
  -t "$TAG" "$CONTEXT"
echo "built $TAG"

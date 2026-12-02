# Ollama with llama3.2:3b built in, for the optional second container of the API pod
# (k8s/components/ollama-sidecar). Build it with scripts/build_ollama_image.sh, which
# copies the model files from a local Ollama and checks each one against its sha256.
ARG OLLAMA_VERSION=0.30.10
FROM ollama/ollama:${OLLAMA_VERSION}

COPY models /models

# Loopback only: the API in the same pod reaches it at 127.0.0.1:11434, and nothing
# outside the pod can. The base image listens on every address; this replaces that.
ENV OLLAMA_MODELS=/models \
    OLLAMA_HOST=127.0.0.1:11434 \
    OLLAMA_NOPRUNE=1 \
    OLLAMA_KEEP_ALIVE=30m \
    OLLAMA_NUM_PARALLEL=1 \
    OLLAMA_MAX_LOADED_MODELS=1 \
    LLAMA_ARG_CACHE_RAM=0 \
    HOME=/home/ollama

USER 10001:10001

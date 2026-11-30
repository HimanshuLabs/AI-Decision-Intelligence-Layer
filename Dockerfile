FROM python:3.14-slim@sha256:9aaa474097d094040649f2162a627c0049b408f52138d980916788d80f04802f

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN python -m pip install --upgrade "pip==25.3"

COPY pyproject.toml README.md constraints.txt ./
COPY src ./src
RUN mkdir -p scripts config
COPY scripts/search_vector_index.py ./scripts/search_vector_index.py
COPY config/prompts.yaml ./config/prompts.yaml

RUN python -m pip install --no-cache-dir --constraint constraints.txt .

ARG REVISION=unknown
LABEL org.opencontainers.image.revision=$REVISION \
      org.opencontainers.image.source=https://github.com/HimanshuLabs/AI-Decision-Intelligence-Layer
RUN useradd --system --uid 10001 --no-create-home app
USER 10001

EXPOSE 8005

CMD ["python", "-m", "uvicorn", "project5_ai.api.app:app", "--host", "0.0.0.0", "--port", "8005"]

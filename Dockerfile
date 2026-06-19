FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PROJECT5_API_HOST=0.0.0.0 \
    PROJECT5_API_PORT=8005

WORKDIR /app

RUN python -m pip install --upgrade "pip==25.3"

COPY pyproject.toml README.md ./
COPY src ./src
RUN mkdir -p scripts config
COPY scripts/search_vector_index.py ./scripts/search_vector_index.py
COPY config/prompts.yaml ./config/prompts.yaml

RUN python -m pip install --no-cache-dir .

EXPOSE 8005

CMD ["python", "-m", "uvicorn", "project5_ai.api.app:app", "--host", "0.0.0.0", "--port", "8005"]

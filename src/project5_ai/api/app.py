"""FastAPI application shell for the Project 5 retrieval API."""

from __future__ import annotations

from fastapi import FastAPI

from project5_ai.api.schemas import HealthResponse

API_VERSION = "0.1.0"


def create_app() -> FastAPI:
    """Create the Project 5 retrieval API application."""
    app = FastAPI(
        title="Project 5 Retrieval API",
        description=(
            "Local-first retrieval API for the Project 5 AI Decision "
            "Intelligence Layer."
        ),
        version=API_VERSION,
    )

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        """Return API health status."""
        return HealthResponse(version=API_VERSION)

    return app


app = create_app()

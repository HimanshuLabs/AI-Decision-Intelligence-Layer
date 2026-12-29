"""FastAPI application shell for the AI-Decision-Intelligence-Layer retrieval API."""

from __future__ import annotations

import json
import os
import time
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from project5_ai.api.answer_audit import (
    answer_failure_audit_payload,
    answer_response_audit_payload,
    is_withheld_answer,
    withheld_reason_codes,
)
from project5_ai.api.answer_service import AnswerServiceError, answer_with_local_index
from project5_ai.api.dependencies import (
    REQUEST_ID_HEADER,
    TRACE_ID_HEADER,
    ApiRequestContext,
    get_request_context,
)
from project5_ai.api.errors import (
    log_request_failure,
    log_request_too_large,
    request_too_large_response,
    request_validation_response,
    service_unavailable,
    unexpected_error_detail,
)
from project5_ai.api.index_state import IndexState, IndexStateCache, read_index_state
from project5_ai.api.metrics import (
    PROVIDER_CALL_COMPLETED,
    PROVIDER_CALL_FAILED,
    PROVIDER_GENERATION_FAILED_REASON,
    UNEXPECTED_ERROR_REASON,
    ApiMetrics,
    answer_refusal_reason,
    create_api_metrics,
    is_provider_failure,
    observe_answer_empty_retrieval,
    observe_answer_failure,
    observe_answer_refusal,
    observe_answer_request_duration,
    observe_answer_response,
    observe_answer_withheld,
    observe_document_search_response,
    observe_invalid_request,
    observe_llm_provider_call,
    observe_llm_provider_failure,
    observe_request_too_large,
    observe_retrieval_response,
    offered_result_count,
    provider_was_called,
    set_index_gauges,
)
from project5_ai.api.relevance import DEFAULT_RELEVANCE_GATE, RelevanceGate
from project5_ai.api.request_limits import (
    MAX_REQUEST_BODY_BYTES,
    MAX_VALIDATION_ERROR_ITEMS,
    Message,
    RequestBodyLimitMiddleware,
    Scope,
    Send,
)
from project5_ai.api.retrieve_service import retrieve_documents_with_local_index
from project5_ai.api.schemas import (
    AnswerRequest,
    AnswerResponse,
    DocumentSearchRequest,
    DocumentSearchResponse,
    HealthResponse,
    IndexStatusResponse,
    IndexSummaryResponse,
    ReadinessResponse,
    RetrieveRequest,
    RetrieveResponse,
)
from project5_ai.api.search_service import (
    DocumentSearchServiceError,
    search_documents_with_local_index,
)
from project5_ai.api.service_settings import ServiceSettings, read_service_settings
from project5_ai.api.source_reads import _source_reads
from project5_ai.llm.ollama_provider import OLLAMA_DEFAULT_BASE_URL
from project5_ai.logging_config import (
    configure_service_logging,
    get_logger,
    remove_service_logging,
    request_context,
    service_log_level,
)

API_VERSION = "0.1.0"
ANSWER_AUDIT_LOGGER = get_logger("project5_ai.api.answer_audit")
SERVICE_LOGGER = get_logger("project5_ai.api.service")
SERVICE_STARTED_EVENT = "service.started"
SERVICE_SETTINGS_EVENT = "service.settings"
UNEXPECTED_ERROR_MESSAGE = "The request failed with an unexpected error."
DEFAULT_INDEX_NAME = "project5_local"
DEFAULT_INDEX_BACKEND = "local_numpy"
DEFAULT_INDEX_PATH = Path("data/generated/vector_index")
ENVIRONMENT_VARIABLE = "PROJECT5_ENVIRONMENT"
DEFAULT_ENVIRONMENT = "local"
ENVIRONMENT_MAX_LENGTH = 40
READY_STATUS = "ready"
NOT_READY_STATUS = "not_ready"
CONSOLE_STATIC_DIRECTORY = Path(__file__).resolve().parent / "static"
CONSOLE_PAGE_PATH = CONSOLE_STATIC_DIRECTORY / "console.html"
CONSOLE_ASSET_NAMES = frozenset({"console.css", "console.js"})


class ConsoleAssets(StaticFiles):
    """The stylesheet and the script of the console, and no other file of its directory.

    The page itself is served by GET /console only.
    """

    async def get_response(self, path: str, scope: Scope) -> Response:
        """Answer 404 for any path but the two assets, else serve it as StaticFiles does."""
        if path not in CONSOLE_ASSET_NAMES:
            raise HTTPException(status_code=404)
        return await super().get_response(path, scope)


DocumentSearchHandler = Callable[
    [DocumentSearchRequest, ApiRequestContext],
    DocumentSearchResponse,
]
RetrieveHandler = Callable[
    [RetrieveRequest, ApiRequestContext],
    RetrieveResponse,
]
AnswerHandler = Callable[
    [AnswerRequest, ApiRequestContext],
    AnswerResponse,
]


def service_environment() -> str:
    """Return the environment name the process was started with.

    It is PROJECT5_ENVIRONMENT. A missing, empty or overlong value gives
    "local", the default of the project settings. No .env file is read.
    """
    value = os.environ.get(ENVIRONMENT_VARIABLE, "").strip()
    if not value or len(value) > ENVIRONMENT_MAX_LENGTH:
        return DEFAULT_ENVIRONMENT
    return value


def listening_port(request: Request) -> int | None:
    """Return the port of the socket that received the request, when it is known."""
    server = request.scope.get("server")
    if not isinstance(server, (tuple, list)) or len(server) != 2:
        return None
    port = server[1]
    if isinstance(port, bool) or not isinstance(port, int) or not 0 < port < 65536:
        return None
    return port


def _manifest_updated_at(manifest: Mapping[str, Any]) -> datetime | None:
    """Return when the index was last written, from its manifest."""
    for key in ("updated_at", "created_at"):
        value = manifest.get(key)
        if not isinstance(value, str):
            continue
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError:
            continue
        if parsed.tzinfo is not None and parsed.utcoffset() is not None:
            return parsed

    return None


def index_status_from_state(
    state: IndexState,
    *,
    index_name: str = DEFAULT_INDEX_NAME,
    backend: str = DEFAULT_INDEX_BACKEND,
) -> IndexStatusResponse:
    """Build the index status response from one verdict on the index."""
    return IndexStatusResponse(
        status=state.status,
        index_name=index_name,
        backend=backend,
        document_count=state.document_count,
        embedding_model=state.embedding_model,
        embedding_model_version=state.embedding_model_version,
        last_updated_at=_manifest_updated_at(state.manifest),
    )


def build_index_status(
    *,
    index_path: Path = DEFAULT_INDEX_PATH,
    index_name: str = DEFAULT_INDEX_NAME,
    backend: str = DEFAULT_INDEX_BACKEND,
) -> IndexStatusResponse:
    """Read the index and build its status response.

    The status is the verdict of read_index_state, which follows the search
    path: an index the search script would refuse is never reported as ok.
    """
    return index_status_from_state(
        read_index_state(index_path),
        index_name=index_name,
        backend=backend,
    )


def _read_json_object(path: Path) -> dict[str, Any]:
    """Return a JSON object from a local artifact, or an empty object on failure."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return {}

    return payload if isinstance(payload, dict) else {}


def _optional_string(value: Any) -> str | None:
    """Return a stripped non-empty string, otherwise None."""
    if not isinstance(value, str):
        return None

    normalized = value.strip()
    return normalized or None


def _non_negative_integer(value: Any, *, fallback: int) -> int:
    """Return a non-negative integer or a safe fallback."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return fallback

    return value


def build_index_summary(
    *,
    index_path: Path = DEFAULT_INDEX_PATH,
    index_name: str = DEFAULT_INDEX_NAME,
    backend: str = DEFAULT_INDEX_BACKEND,
    state: IndexState | None = None,
) -> IndexSummaryResponse:
    """Build a safe browser-facing index summary from local artifacts.

    state is the verdict on the index to report. When it is not given, the
    index is read here.
    """
    active_state = state if state is not None else read_index_state(index_path)
    index_status = index_status_from_state(
        active_state,
        index_name=index_name,
        backend=backend,
    )
    manifest = active_state.manifest
    watermark_state = _read_json_object(
        index_path.parent / "state" / "watermarks.json"
    )

    document_count = index_status.document_count
    vector_count = _non_negative_integer(
        manifest.get("vector_count"),
        fallback=document_count,
    )

    dimension_value = manifest.get("dimension")
    embedding_dimension = (
        dimension_value
        if (
            isinstance(dimension_value, int)
            and not isinstance(dimension_value, bool)
            and dimension_value > 0
        )
        else None
    )

    high_watermarks: dict[str, str] = {}
    raw_high_watermarks = watermark_state.get("high_watermarks")

    if isinstance(raw_high_watermarks, dict):
        for source_key, watermark in raw_high_watermarks.items():
            normalized_source_key = _optional_string(source_key)
            normalized_watermark = _optional_string(watermark)

            if normalized_source_key and normalized_watermark:
                high_watermarks[normalized_source_key] = normalized_watermark

    return IndexSummaryResponse(
        status=(
            "error"
            if index_status.status == "error"
            else "ok"
            if max(document_count, vector_count) > 0
            else "empty"
        ),
        index_name=index_name,
        backend=backend,
        collection_name=_optional_string(manifest.get("collection_name")) or index_name,
        index_version=(
            _optional_string(manifest.get("index_version"))
            or _optional_string(watermark_state.get("index_version"))
        ),
        document_count=document_count,
        vector_count=vector_count,
        embedding_dimension=embedding_dimension,
        vector_dtype=_optional_string(manifest.get("vector_dtype")),
        embedding_model=index_status.embedding_model,
        embedding_model_version=index_status.embedding_model_version,
        input_sha256=_optional_string(manifest.get("input_sha256")),
        index_updated_at=_optional_string(manifest.get("updated_at")),
        watermark_state_version=_optional_string(
            watermark_state.get("schema_version")
        ),
        watermarks_updated_at=_optional_string(watermark_state.get("updated_at")),
        high_watermark_count=len(high_watermarks),
        high_watermarks=high_watermarks,
        source_reads=_source_reads(manifest.get("source_reads")),
    )


def build_local_document_search_handler(index_path: Path) -> DocumentSearchHandler:
    """Build the default local document search handler."""

    def handler(
        request: DocumentSearchRequest,
        context: ApiRequestContext,
    ) -> DocumentSearchResponse:
        return search_documents_with_local_index(
            request=request,
            context=context,
            index_path=index_path,
        )

    return handler


def build_local_retrieve_handler(index_path: Path) -> RetrieveHandler:
    """Build the default local retrieve handler."""

    def handler(
        request: RetrieveRequest,
        context: ApiRequestContext,
    ) -> RetrieveResponse:
        return retrieve_documents_with_local_index(
            request=request,
            context=context,
            index_path=index_path,
        )

    return handler


def build_local_answer_handler(
    index_path: Path,
    relevance_gate: RelevanceGate = DEFAULT_RELEVANCE_GATE,
    ollama_base_url: str = OLLAMA_DEFAULT_BASE_URL,
) -> AnswerHandler:
    """Build the default local answer handler.

    The gate and the Ollama address are server settings. The handler takes
    neither from the request.
    """

    def handler(
        request: AnswerRequest,
        context: ApiRequestContext,
    ) -> AnswerResponse:
        return answer_with_local_index(
            request=request,
            context=context,
            index_path=index_path,
            relevance_gate=relevance_gate,
            ollama_base_url=ollama_base_url,
        )

    return handler


def observe_completed_answer(
    *,
    metrics: ApiMetrics,
    request: AnswerRequest,
    response: AnswerResponse,
    duration_seconds: float,
) -> None:
    """Record the metrics of an answer request that got a 200 response.

    Every count here can be read off the audit record of the same request:
    the empty-retrieval counter rises when retrieval_total_results is 0, the
    provider-call counter when a provider was called, the withheld counter for
    the event answer.withheld, and the refusal counter for the answer status
    insufficient_evidence.
    """
    provider = response.provider_name or request.llm_provider
    answer_metadata = response.answer_metadata

    observe_answer_response(
        metrics=metrics,
        status=response.status,
        answer_status=response.answer_status,
        provider=provider,
        generation_latency_ms=response.generation_latency_ms,
    )
    observe_answer_request_duration(
        metrics=metrics,
        provider=provider,
        answer_status=response.answer_status,
        duration_seconds=duration_seconds,
    )
    if offered_result_count(answer_metadata, fallback=response.total_results) == 0:
        observe_answer_empty_retrieval(metrics=metrics, mode=request.mode)
    if provider_was_called(answer_metadata, provider_name=response.provider_name):
        observe_llm_provider_call(
            metrics=metrics,
            provider=provider,
            outcome=PROVIDER_CALL_COMPLETED,
        )
    if is_withheld_answer(response):
        observe_answer_withheld(metrics=metrics, provider=provider)
    if response.answer_status == "insufficient_evidence":
        observe_answer_refusal(
            metrics=metrics,
            reason=answer_refusal_reason(answer_metadata),
        )


def observe_failed_answer(
    *,
    metrics: ApiMetrics,
    request: AnswerRequest,
    answer_status: str,
    failure_reason: str,
    search_failed: bool,
    duration_seconds: float,
    provider_called: bool = False,
) -> None:
    """Record the metrics of an answer request that got a 503 or a 500 response.

    failure_reason is the reason of the failure log line and of the audit
    record; the failure counter rises under it. After a failed search nothing
    else rises. After a failed answer the provider-failure counter rises only
    when the provider was unavailable or its call failed, and the provider-call
    counter only when a call was made: a provider that was reached and then lost
    is unavailable, and its call counts all the same.
    """
    provider = request.llm_provider

    observe_answer_response(
        metrics=metrics,
        status="error",
        answer_status=answer_status,
        provider=provider,
        generation_latency_ms=None,
    )
    observe_answer_request_duration(
        metrics=metrics,
        provider=provider,
        answer_status=answer_status,
        duration_seconds=duration_seconds,
    )
    observe_answer_failure(metrics=metrics, reason=failure_reason)
    if search_failed:
        return
    if is_provider_failure(failure_reason):
        observe_llm_provider_failure(
            metrics=metrics,
            provider=provider,
            error_code="ANSWER_GENERATION_FAILED",
        )
    if provider_called or failure_reason == PROVIDER_GENERATION_FAILED_REASON:
        observe_llm_provider_call(
            metrics=metrics,
            provider=provider,
            outcome=PROVIDER_CALL_FAILED,
        )


@asynccontextmanager
async def service_lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Turn the service log on while the server runs.

    The web server runs this once at start and once at stop. Until it has run,
    the process has no handler for the project5_ai loggers, so audit records of
    completed answers are dropped and warnings lose their fields.
    """
    configure_service_logging()
    SERVICE_LOGGER.info(
        "service started",
        extra={
            "event": SERVICE_STARTED_EVENT,
            "version": API_VERSION,
            "log_level": service_log_level(),
        },
    )
    settings_fields = getattr(app.state, "service_settings_fields", None)
    if isinstance(settings_fields, dict):
        SERVICE_LOGGER.info(
            "service settings",
            extra={"event": SERVICE_SETTINGS_EVENT, **settings_fields},
        )
    try:
        yield
    finally:
        remove_service_logging()


def create_app(
    index_path: Path = DEFAULT_INDEX_PATH,
    document_search_handler: DocumentSearchHandler | None = None,
    retrieve_handler: RetrieveHandler | None = None,
    answer_handler: AnswerHandler | None = None,
    api_metrics: ApiMetrics | None = None,
    relevance_gate: RelevanceGate | None = None,
    service_settings: ServiceSettings | None = None,
) -> FastAPI:
    """Create the AI-Decision-Intelligence-Layer retrieval API application.

    service_settings are the operator settings. When they are not given they
    are read from the process environment, here and only here; a value that is
    present but wrong raises ServiceSettingsError, so the process does not
    start. relevance_gate, when given, replaces the gate of those settings.
    Both are server settings; no request can change them.
    """
    active_settings = service_settings or read_service_settings()
    active_gate = relevance_gate or RelevanceGate(
        min_query_term_coverage=active_settings.min_query_term_coverage,
    )
    active_document_search_handler = (
        document_search_handler or build_local_document_search_handler(index_path)
    )
    active_retrieve_handler = retrieve_handler or build_local_retrieve_handler(index_path)
    active_answer_handler = answer_handler or build_local_answer_handler(
        index_path,
        active_gate,
        active_settings.ollama_base_url,
    )
    active_api_metrics = api_metrics or create_api_metrics()

    environment = service_environment()

    # One verdict on the index for /ready, /index/status, /index/summary and
    # the index gauges. read_index_state is looked up when it is called.
    index_states = IndexStateCache(
        index_path=index_path,
        read_state=lambda: read_index_state(index_path),
    )

    app = FastAPI(
        title="AI-Decision-Intelligence-Layer Retrieval API",
        description=(
            "Local-first retrieval API for the AI Decision "
            "Intelligence Layer."
        ),
        version=API_VERSION,
        lifespan=service_lifespan,
    )

    @app.exception_handler(RequestValidationError)
    async def request_validation_failed(
        request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        """Answer an invalid request with a 422 body that can always be encoded.

        The refusal is counted here, where its log line is written.
        """
        observe_invalid_request(metrics=active_api_metrics, path=request.url.path)
        return request_validation_response(request, exc)

    # What the start-up log line says about the settings. The address is given
    # as host and port, which cannot hold a credential.
    app.state.service_settings_fields = {
        "ollama_host": active_settings.ollama_host,
        "ollama_port": active_settings.ollama_port,
        "min_query_term_coverage": active_gate.min_query_term_coverage,
        "max_request_body_bytes": MAX_REQUEST_BODY_BYTES,
        "max_validation_error_items": MAX_VALIDATION_ERROR_ITEMS,
    }

    async def reject_body(scope: Scope, declared_bytes: int | None, send: Send) -> None:
        """Refuse a body over the limit: count it, log one line, answer 413."""
        path = str(scope.get("path", ""))
        headers = {
            name.decode("latin-1").lower(): value.decode("latin-1")
            for name, value in scope.get("headers", ())
        }
        observe_request_too_large(metrics=active_api_metrics, path=path)
        log_request_too_large(
            path=path,
            request_id=headers.get(REQUEST_ID_HEADER.lower()) or "-",
            trace_id=headers.get(TRACE_ID_HEADER.lower()) or "-",
            declared_bytes=declared_bytes,
            limit_bytes=MAX_REQUEST_BODY_BYTES,
        )

        async def no_more_body() -> Message:
            return {"type": "http.disconnect"}

        await request_too_large_response()(scope, no_more_body, send)

    app.add_middleware(
        RequestBodyLimitMiddleware,
        max_bytes=MAX_REQUEST_BODY_BYTES,
        reject=reject_body,
    )

    app.mount(
        "/console/assets",
        ConsoleAssets(directory=str(CONSOLE_STATIC_DIRECTORY)),
        name="decision-console-assets",
    )

    @app.get("/console", include_in_schema=False, response_class=FileResponse)
    def console() -> FileResponse:
        """Serve the retrieval-first decision intelligence console."""
        return FileResponse(CONSOLE_PAGE_PATH, media_type="text/html")

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        """Return that the process is up. It reads no file and no index.

        environment is PROJECT5_ENVIRONMENT as the process was started with it.
        api_port is the port of the socket that received this request.
        """
        return HealthResponse(
            version=API_VERSION,
            environment=environment,
            api_port=listening_port(request),
        )

    @app.get(
        "/ready",
        response_model=ReadinessResponse,
        responses={503: {"model": ReadinessResponse}},
    )
    def ready() -> JSONResponse:
        """Return 200 when the index can answer a search with documents, else 503.

        The body carries a fixed reason code and a fixed sentence. The index is
        read only when its files changed since the last look; this route is a
        plain function, so that read runs in a worker thread.
        """
        state = index_states.get()
        body = ReadinessResponse(
            status=READY_STATUS if state.is_ready else NOT_READY_STATUS,
            reason=state.reason,
            message=state.message,
        )
        return JSONResponse(
            status_code=200 if state.is_ready else 503,
            content=body.model_dump(mode="json"),
        )

    @app.get("/index/status", response_model=IndexStatusResponse)
    def index_status() -> IndexStatusResponse:
        """Return local vector index status."""
        return index_status_from_state(index_states.get())

    @app.get("/index/summary", response_model=IndexSummaryResponse)
    def index_summary() -> IndexSummaryResponse:
        """Return safe local index metadata for the operator console."""
        return build_index_summary(index_path=index_path, state=index_states.get())

    @app.get("/metrics", response_class=Response)
    def metrics() -> Response:
        """Return Prometheus text exposition for API metrics.

        The index gauges are set first, from the same verdict that /ready and
        /index/status report. That reads the index only when its files changed
        since the last look. This route is a plain function on purpose: the web
        server runs it in a worker thread, so reading the index never blocks
        the event loop.
        """
        state = index_states.get()
        set_index_gauges(
            metrics=active_api_metrics,
            index_name=DEFAULT_INDEX_NAME,
            backend=DEFAULT_INDEX_BACKEND,
            status=state.status,
            document_count=state.document_count,
        )
        return Response(
            content=generate_latest(active_api_metrics.registry),
            media_type=CONTENT_TYPE_LATEST,
        )

    @app.post("/documents/search", response_model=DocumentSearchResponse)
    def documents_search(
        request: DocumentSearchRequest,
        context: Annotated[ApiRequestContext, Depends(get_request_context)],
    ) -> DocumentSearchResponse:
        """Return document search results from the local retrieval index."""
        try:
            response = active_document_search_handler(request=request, context=context)
        except DocumentSearchServiceError as exc:
            observe_document_search_response(
                metrics=active_api_metrics,
                status="error",
                mode=request.mode,
            )
            log_request_failure(
                event="search_failed",
                context=context,
                reason=exc.reason.value,
                query=request.query,
                detail=exc.detail,
            )
            raise service_unavailable(
                context=context,
                code="RETRIEVAL_FAILED",
                message=exc.public_message,
            ) from exc

        except Exception as exc:
            # Nothing expected this: count it and log it, then let it go on.
            observe_document_search_response(
                metrics=active_api_metrics,
                status="error",
                mode=request.mode,
            )
            log_request_failure(
                event="search_failed",
                context=context,
                reason=UNEXPECTED_ERROR_REASON,
                query=request.query,
                detail=unexpected_error_detail(exc),
            )
            raise

        observe_document_search_response(
            metrics=active_api_metrics,
            status=response.status,
            mode=request.mode,
        )
        return response

    @app.post("/retrieve", response_model=RetrieveResponse)
    def retrieve(
        request: RetrieveRequest,
        context: Annotated[ApiRequestContext, Depends(get_request_context)],
    ) -> RetrieveResponse:
        """Return retrieval evidence without answer generation or LLM calls."""
        started_at = time.perf_counter()
        try:
            response = active_retrieve_handler(request=request, context=context)
        except DocumentSearchServiceError as exc:
            latency_ms = (time.perf_counter() - started_at) * 1000
            observe_retrieval_response(
                metrics=active_api_metrics,
                status="error",
                mode=request.mode,
                latency_ms=latency_ms,
                result_count=0,
            )
            log_request_failure(
                event="search_failed",
                context=context,
                reason=exc.reason.value,
                query=request.query,
                detail=exc.detail,
            )
            raise service_unavailable(
                context=context,
                code="RETRIEVAL_FAILED",
                message=exc.public_message,
            ) from exc

        except Exception as exc:
            observe_retrieval_response(
                metrics=active_api_metrics,
                status="error",
                mode=request.mode,
                latency_ms=(time.perf_counter() - started_at) * 1000,
                result_count=0,
            )
            log_request_failure(
                event="search_failed",
                context=context,
                reason=UNEXPECTED_ERROR_REASON,
                query=request.query,
                detail=unexpected_error_detail(exc),
            )
            raise

        latency_ms = (time.perf_counter() - started_at) * 1000
        observe_retrieval_response(
            metrics=active_api_metrics,
            status=response.status,
            mode=request.mode,
            latency_ms=latency_ms,
            result_count=response.total_results,
        )
        return response

    @app.post("/answer", response_model=AnswerResponse)
    def answer(
        request: AnswerRequest,
        context: Annotated[ApiRequestContext, Depends(get_request_context)],
    ) -> AnswerResponse:
        """Retrieve evidence first, then generate a grounded answer."""
        started_at = time.perf_counter()
        with request_context(context.request_id):
            try:
                response = active_answer_handler(request=request, context=context)
            except DocumentSearchServiceError as exc:
                observe_failed_answer(
                    metrics=active_api_metrics,
                    request=request,
                    answer_status="retrieval_failed",
                    failure_reason=exc.reason.value,
                    search_failed=True,
                    duration_seconds=time.perf_counter() - started_at,
                )
                audit_payload = answer_failure_audit_payload(
                    request=request,
                    context=context,
                    error_code="RETRIEVAL_FAILED",
                    error_reason=exc.reason.value,
                    error_message=exc.public_message,
                )
                ANSWER_AUDIT_LOGGER.warning(
                    "answer retrieval failed",
                    extra=audit_payload,
                )
                log_request_failure(
                    event="search_failed",
                    context=context,
                    reason=exc.reason.value,
                    query=request.query,
                    detail=exc.detail,
                )
                raise service_unavailable(
                    context=context,
                    code="RETRIEVAL_FAILED",
                    message=exc.public_message,
                ) from exc
            except AnswerServiceError as exc:
                observe_failed_answer(
                    metrics=active_api_metrics,
                    request=request,
                    answer_status="generation_failed",
                    failure_reason=exc.reason,
                    search_failed=False,
                    duration_seconds=time.perf_counter() - started_at,
                    provider_called=exc.provider_called,
                )
                audit_payload = answer_failure_audit_payload(
                    request=request,
                    context=context,
                    error_code="ANSWER_GENERATION_FAILED",
                    error_reason=exc.reason,
                    error_message=exc.public_message,
                )
                ANSWER_AUDIT_LOGGER.warning(
                    "answer generation failed",
                    extra=audit_payload,
                )
                log_request_failure(
                    event="answer_failed",
                    context=context,
                    reason=exc.reason,
                    query=request.query,
                    detail=exc.detail,
                )
                raise service_unavailable(
                    context=context,
                    code="ANSWER_GENERATION_FAILED",
                    message=exc.public_message,
                ) from exc

            except Exception as exc:
                observe_failed_answer(
                    metrics=active_api_metrics,
                    request=request,
                    answer_status="unexpected_error",
                    failure_reason=UNEXPECTED_ERROR_REASON,
                    search_failed=False,
                    duration_seconds=time.perf_counter() - started_at,
                )
                ANSWER_AUDIT_LOGGER.warning(
                    "answer failed unexpectedly",
                    extra=answer_failure_audit_payload(
                        request=request,
                        context=context,
                        error_code="UNEXPECTED_ERROR",
                        error_reason=UNEXPECTED_ERROR_REASON,
                        error_message=UNEXPECTED_ERROR_MESSAGE,
                    ),
                )
                log_request_failure(
                    event="answer_failed",
                    context=context,
                    reason=UNEXPECTED_ERROR_REASON,
                    query=request.query,
                    detail=unexpected_error_detail(exc),
                )
                raise

            observe_completed_answer(
                metrics=active_api_metrics,
                request=request,
                response=response,
                duration_seconds=time.perf_counter() - started_at,
            )
            audit_payload = answer_response_audit_payload(response)
            if is_withheld_answer(response):
                ANSWER_AUDIT_LOGGER.warning("answer withheld", extra=audit_payload)
                log_request_failure(
                    event="answer_withheld",
                    context=context,
                    reason="grounding_rejected",
                    query=request.query,
                    detail="reasons=" + "; ".join(withheld_reason_codes(response)),
                )
            else:
                ANSWER_AUDIT_LOGGER.info("answer completed", extra=audit_payload)
            return response

    return app


app = create_app()

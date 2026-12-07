"""FastAPI application factory.

Run with: `uvicorn rag_service.api.app:create_app --factory`.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

import structlog
from fastapi import APIRouter, Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware

from rag_service import __version__
from rag_service.api.container import Container, build_container
from rag_service.api.deps import authenticate
from rag_service.api.errors import register_error_handlers
from rag_service.api.middleware import (
    REQUEST_ID_HEADER,
    BodySizeLimitMiddleware,
    RequestContextMiddleware,
)
from rag_service.api.routers import collections, documents, health, query
from rag_service.core.config import Settings, get_settings
from rag_service.core.logging import configure_logging
from rag_service.schemas.api import ErrorResponse

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

logger = structlog.get_logger(__name__)

MULTIPART_OVERHEAD_BYTES = 64 * 1024

_ERROR_RESPONSES: dict[int | str, dict[str, object]] = {
    status: {"model": ErrorResponse} for status in (401, 404, 409, 413, 415, 422, 429, 500, 502)
}


def create_app(settings: Settings | None = None, *, container: Container | None = None) -> FastAPI:
    """Build the app. Pass `container` to inject pre-built dependencies (tests)."""
    if settings is None:
        settings = container.settings if container is not None else get_settings()
    configure_logging(settings.log_level, settings.log_format)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        owns_container = container is None
        app.state.container = container or build_container(settings)
        # Load the embedding model in the background so the first query is not slow,
        # without making startup depend on it.
        warm_up = asyncio.create_task(_warm_up(app.state.container))
        try:
            yield
        finally:
            warm_up.cancel()
            if owns_container:
                await app.state.container.aclose()

    app = FastAPI(
        title="rag-service",
        version=__version__,
        summary="Hybrid retrieval and cited answers over your documents.",
        lifespan=lifespan,
        responses=_ERROR_RESPONSES,
    )
    if container is not None:
        app.state.container = container  # usable without running the lifespan

    register_error_handlers(app)

    v1 = APIRouter(prefix="/v1", dependencies=[Depends(authenticate)])
    v1.include_router(collections.router)
    v1.include_router(documents.router)
    v1.include_router(query.router)
    app.include_router(health.router)
    app.include_router(v1)

    # Middleware runs outermost-last-added: request context wraps everything, including
    # CORS preflights and size-limit rejections.
    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origins,
            allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
            allow_headers=["Content-Type", "X-API-Key", REQUEST_ID_HEADER],
            expose_headers=[REQUEST_ID_HEADER, "Retry-After"],
            max_age=600,
        )
    app.add_middleware(
        BodySizeLimitMiddleware, max_bytes=settings.max_upload_bytes + MULTIPART_OVERHEAD_BYTES
    )
    app.add_middleware(RequestContextMiddleware)
    return app


async def _warm_up(container: Container) -> None:
    try:
        await container.embedder.warm_up()
        logger.info("embedder.ready")
    except Exception:
        logger.exception("embedder.warm_up_failed")

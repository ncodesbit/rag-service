"""Liveness and readiness probes (unversioned, unauthenticated)."""

from __future__ import annotations

import asyncio
from typing import Literal

import structlog
from fastapi import APIRouter
from fastapi.responses import JSONResponse
from sqlalchemy import text

from rag_service.api.deps import ContainerDep
from rag_service.schemas.api import HealthResponse, ReadinessResponse

logger = structlog.get_logger(__name__)
router = APIRouter(tags=["health"])

CHECK_TIMEOUT_SECONDS = 2.0
CheckResult = Literal["ok", "error", "disabled"]


@router.get("/healthz", response_model=HealthResponse)
async def healthz() -> HealthResponse:
    return HealthResponse()


@router.get(
    "/readyz",
    response_model=ReadinessResponse,
    responses={503: {"model": ReadinessResponse, "description": "A dependency is unavailable"}},
)
async def readyz(container: ContainerDep) -> JSONResponse:
    database: CheckResult = "ok"
    try:
        async with asyncio.timeout(CHECK_TIMEOUT_SECONDS), container.engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
    except Exception as exc:  # noqa: BLE001 - any failure means "not ready"
        logger.warning("readyz.database_failed", error=type(exc).__name__)
        database = "error"

    redis: CheckResult = "disabled"
    if container.redis is not None:
        try:
            async with asyncio.timeout(CHECK_TIMEOUT_SECONDS):
                await container.redis.ping()
            redis = "ok"
        except Exception as exc:  # noqa: BLE001 - any failure means "not ready"
            logger.warning("readyz.redis_failed", error=type(exc).__name__)
            redis = "error"

    healthy = database == "ok" and redis != "error"
    body = ReadinessResponse(
        status="ok" if healthy else "error", checks={"database": database, "redis": redis}
    )
    return JSONResponse(status_code=200 if healthy else 503, content=body.model_dump())

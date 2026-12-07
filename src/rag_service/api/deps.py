"""FastAPI dependencies: container access, sessions, auth, rate limiting, services."""

from __future__ import annotations

import hashlib
import hmac
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Annotated

import structlog
from fastapi import Depends, Request
from redis.exceptions import RedisError
from sqlalchemy.ext.asyncio import AsyncSession

from rag_service.api.container import Container
from rag_service.core.config import Settings
from rag_service.core.errors import RateLimitedError, UnauthorizedError
from rag_service.retrieval.search import SearchService
from rag_service.services.answers import AnswerService
from rag_service.services.collections import CollectionService
from rag_service.services.documents import DocumentService

logger = structlog.get_logger(__name__)


def get_container(request: Request) -> Container:
    container: Container = request.app.state.container
    return container


ContainerDep = Annotated[Container, Depends(get_container)]


def get_settings(container: ContainerDep) -> Settings:
    return container.settings


SettingsDep = Annotated[Settings, Depends(get_settings)]


async def get_session(container: ContainerDep) -> AsyncIterator[AsyncSession]:
    async with container.sessionmaker() as session:
        yield session


SessionDep = Annotated[AsyncSession, Depends(get_session)]


@dataclass(frozen=True, slots=True)
class Principal:
    key_fingerprint: str | None
    """Short hash of the presented API key (never the key itself), or None if auth is off."""


def authenticate(request: Request, settings: SettingsDep) -> Principal:
    if not settings.auth_enabled:
        return Principal(key_fingerprint=None)
    presented = request.headers.get("X-API-Key", "")
    # Compare against every key without short-circuiting, in constant time per key.
    matched = False
    for key in settings.api_keys:
        matched |= hmac.compare_digest(presented.encode(), key.encode())
    if not presented or not matched:
        raise UnauthorizedError("Missing or invalid API key")
    fingerprint = hashlib.sha256(presented.encode()).hexdigest()[:16]
    structlog.contextvars.bind_contextvars(api_key=fingerprint)
    return Principal(key_fingerprint=fingerprint)


PrincipalDep = Annotated[Principal, Depends(authenticate)]


async def enforce_rate_limit(
    request: Request, container: ContainerDep, principal: PrincipalDep
) -> None:
    limiter = container.rate_limiter
    if limiter is None:
        return
    if principal.key_fingerprint is not None:
        identity = f"key:{principal.key_fingerprint}"
    else:
        identity = f"ip:{request.client.host if request.client else 'unknown'}"
    try:
        decision = await limiter.hit(identity)
    except RedisError:
        # Fail open: losing rate limiting briefly beats failing every query.
        logger.warning("ratelimit.unavailable", exc_info=True)
        return
    if not decision.allowed:
        raise RateLimitedError(decision.retry_after_seconds)


def get_collection_service(session: SessionDep) -> CollectionService:
    return CollectionService(session)


def get_document_service(session: SessionDep, settings: SettingsDep) -> DocumentService:
    return DocumentService(
        session,
        max_upload_bytes=settings.max_upload_bytes,
        job_max_attempts=settings.job_max_attempts,
    )


def get_search_service(session: SessionDep, container: ContainerDep) -> SearchService:
    return SearchService(
        session,
        container.embedder,
        container.vector_tuning,
        candidates=container.settings.retrieval_candidates,
        rrf_k=container.settings.rrf_k,
    )


def get_answer_service(container: ContainerDep) -> AnswerService:
    return AnswerService(container.generator)


CollectionServiceDep = Annotated[CollectionService, Depends(get_collection_service)]
DocumentServiceDep = Annotated[DocumentService, Depends(get_document_service)]
SearchServiceDep = Annotated[SearchService, Depends(get_search_service)]
AnswerServiceDep = Annotated[AnswerService, Depends(get_answer_service)]

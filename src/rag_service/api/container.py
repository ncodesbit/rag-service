"""Composition root for the API process: builds and owns long-lived resources."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from redis.asyncio import Redis

from rag_service.api.ratelimit import RateLimiter
from rag_service.core.db import create_engine, create_sessionmaker
from rag_service.generation.factory import build_generator
from rag_service.retrieval.embedders import build_embedder
from rag_service.retrieval.search import VectorSearchTuning

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

    from rag_service.core.config import Settings
    from rag_service.generation.base import AnswerGenerator
    from rag_service.retrieval.embedders import Embedder


@dataclass(slots=True)
class Container:
    settings: Settings
    engine: AsyncEngine
    sessionmaker: async_sessionmaker[AsyncSession]
    embedder: Embedder
    generator: AnswerGenerator
    vector_tuning: VectorSearchTuning
    redis: Redis | None = None
    rate_limiter: RateLimiter | None = None

    async def aclose(self) -> None:
        await self.generator.aclose()
        if self.redis is not None:
            await self.redis.aclose()
        await self.engine.dispose()


def build_container(
    settings: Settings,
    *,
    embedder: Embedder | None = None,
    generator: AnswerGenerator | None = None,
    redis: Redis | None = None,
) -> Container:
    """Wire the API's dependencies. Keyword overrides exist for tests."""
    engine = create_engine(settings)
    if redis is None and settings.redis_url:
        redis = Redis.from_url(settings.redis_url, socket_timeout=2, socket_connect_timeout=2)
    return Container(
        settings=settings,
        engine=engine,
        sessionmaker=create_sessionmaker(engine),
        embedder=embedder or build_embedder(settings),
        generator=generator or build_generator(settings),
        vector_tuning=VectorSearchTuning(settings.hnsw_ef_search),
        redis=redis,
        rate_limiter=(
            RateLimiter(redis, limit=settings.rate_limit_per_minute) if redis is not None else None
        ),
    )

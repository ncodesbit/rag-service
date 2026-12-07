"""Integration fixtures: a throwaway PostgreSQL database per test session.

`DATABASE_URL` must point at a PostgreSQL server with the pgvector extension available and a
role allowed to create databases. The tests never touch that database's own tables: they
create `rag_test_<random>`, migrate it, and drop it at the end.
"""

from __future__ import annotations

import asyncio
import os
import uuid
from collections.abc import AsyncIterator, Iterator
from pathlib import Path

import asyncpg
import httpx
import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from rag_service.api.app import create_app
from rag_service.api.container import Container, build_container
from rag_service.core.config import Settings
from rag_service.core.db import create_engine, create_sessionmaker
from rag_service.generation.extractive import ExtractiveAnswerGenerator
from rag_service.jobs.worker import Worker
from rag_service.retrieval.embedders import HashingEmbedder
from rag_service.worker import build_worker

ROOT = Path(__file__).resolve().parents[2]
TABLES = "collections, documents, document_contents, chunks, jobs"


def _plain_dsn(url: str, database: str | None = None) -> str:
    parsed = make_url(url).set(drivername="postgresql")
    if database is not None:
        parsed = parsed.set(database=database)
    return parsed.render_as_string(hide_password=False)


async def _admin(url: str, statement: str) -> None:
    connection = await asyncpg.connect(_plain_dsn(url))
    try:
        await connection.execute(statement)
    finally:
        await connection.close()


def create_database(base_url: str) -> str:
    """Create an empty database next to `base_url`'s and return its SQLAlchemy URL."""
    name = f"rag_test_{uuid.uuid4().hex[:12]}"
    asyncio.run(_admin(base_url, f'CREATE DATABASE "{name}"'))
    return make_url(base_url).set(database=name).render_as_string(hide_password=False)


def drop_database(base_url: str, url: str) -> None:
    name = make_url(url).database
    asyncio.run(_admin(base_url, f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))


def alembic_config(url: str) -> Config:
    config = Config(str(ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(ROOT / "migrations"))
    config.attributes["database_url"] = url
    config.attributes["skip_logging_config"] = True
    return config


@pytest.fixture(scope="session")
def base_database_url() -> str:
    url = os.environ.get("DATABASE_URL")
    if not url:
        pytest.skip("DATABASE_URL is not set; integration tests need PostgreSQL with pgvector")
    return url


@pytest.fixture(scope="session")
def database_url(base_database_url: str) -> Iterator[str]:
    url = create_database(base_database_url)
    try:
        command.upgrade(alembic_config(url), "head")
        yield url
    finally:
        drop_database(base_database_url, url)


@pytest.fixture
def settings(database_url: str) -> Settings:
    return Settings(
        database_url=database_url,
        embedder="hashing",
        answer_provider="extractive",
        log_level="WARNING",
        worker_concurrency=2,
        job_max_attempts=3,
        job_backoff_base_seconds=0.5,
        job_backoff_max_seconds=2,
        job_lease_seconds=30,
        job_heartbeat_seconds=5,
        _env_file=None,
    )


@pytest.fixture
async def engine(settings: Settings) -> AsyncIterator[AsyncEngine]:
    engine = create_engine(settings)
    async with engine.begin() as connection:
        await connection.execute(text(f"TRUNCATE {TABLES} CASCADE"))
    try:
        yield engine
    finally:
        await engine.dispose()


@pytest.fixture
def sessionmaker(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    return create_sessionmaker(engine)


@pytest.fixture
async def container(settings: Settings, engine: AsyncEngine) -> AsyncIterator[Container]:
    container = build_container(
        settings, embedder=HashingEmbedder(), generator=ExtractiveAnswerGenerator()
    )
    try:
        yield container
    finally:
        await container.aclose()


@pytest.fixture
async def client(container: Container) -> AsyncIterator[httpx.AsyncClient]:
    app = create_app(container.settings, container=container)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        yield client


@pytest.fixture
def worker(settings: Settings, container: Container) -> Worker:
    return build_worker(settings, container.sessionmaker, container.embedder, listen=False)

from __future__ import annotations

import asyncio
from collections.abc import Iterator

import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import Connection, inspect, text
from sqlalchemy.ext.asyncio import create_async_engine

from rag_service.db.models import Base
from tests.integration.conftest import alembic_config, create_database, drop_database

pytestmark = pytest.mark.integration


@pytest.fixture
def fresh_database(base_database_url: str) -> Iterator[str]:
    url = create_database(base_database_url)
    try:
        yield url
    finally:
        drop_database(base_database_url, url)


async def _inspect(url: str) -> dict[str, object]:
    engine = create_async_engine(url)
    try:
        async with engine.connect() as connection:

            def describe(sync: Connection) -> dict[str, object]:
                inspector = inspect(sync)
                return {
                    "tables": set(inspector.get_table_names()),
                    "chunk_indexes": {ix["name"] for ix in inspector.get_indexes("chunks")}
                    if inspector.has_table("chunks")
                    else set(),
                    "diff": compare_metadata(MigrationContext.configure(sync), Base.metadata)
                    if inspector.has_table("chunks")
                    else None,
                }

            info = await connection.run_sync(describe)
            info["vector"] = await connection.scalar(
                text("SELECT count(*) FROM pg_extension WHERE extname = 'vector'")
            )
            return info
    finally:
        await engine.dispose()


def test_migrations_upgrade_downgrade_and_match_models(fresh_database: str) -> None:
    config = alembic_config(fresh_database)

    command.upgrade(config, "head")
    info = asyncio.run(_inspect(fresh_database))
    assert {"collections", "documents", "document_contents", "chunks", "jobs"} <= info["tables"]  # type: ignore[operator]
    assert info["vector"] == 1
    assert {"ix_chunks_embedding_hnsw", "ix_chunks_tsv"} <= info["chunk_indexes"]  # type: ignore[operator]
    assert info["diff"] == [], "ORM models and migrations have drifted"

    command.downgrade(config, "base")
    assert "chunks" not in asyncio.run(_inspect(fresh_database))["tables"]  # type: ignore[operator]

    command.upgrade(config, "head")  # and back up again cleanly
    assert "chunks" in asyncio.run(_inspect(fresh_database))["tables"]  # type: ignore[operator]

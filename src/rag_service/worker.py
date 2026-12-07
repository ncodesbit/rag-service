"""Worker process entrypoint: `python -m rag_service.worker`.

Runs the ingestion job loop until SIGTERM/SIGINT, then stops claiming work and gives
in-flight jobs `WORKER_SHUTDOWN_TIMEOUT_SECONDS` to finish before handing them back.
"""

from __future__ import annotations

import asyncio
import signal
from typing import TYPE_CHECKING

from rag_service.core.config import Settings, get_settings
from rag_service.core.db import create_engine, create_sessionmaker
from rag_service.core.logging import configure_logging
from rag_service.ingestion.pipeline import IngestionPipeline
from rag_service.jobs.backoff import BackoffPolicy
from rag_service.jobs.handlers import build_handlers
from rag_service.jobs.queue import JobQueue
from rag_service.jobs.worker import Worker
from rag_service.retrieval.embedders import build_embedder

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

    from rag_service.retrieval.embedders import Embedder


def build_worker(
    settings: Settings,
    sessionmaker: async_sessionmaker[AsyncSession],
    embedder: Embedder,
    *,
    listen: bool = True,
) -> Worker:
    """Wire queue, pipeline and handlers into a worker. Also used by tests and the eval."""
    pipeline = IngestionPipeline(
        sessionmaker,
        embedder,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        embed_batch_size=settings.embedding_batch_size,
    )
    queue = JobQueue(
        sessionmaker,
        lease_seconds=settings.job_lease_seconds,
        backoff=BackoffPolicy(settings.job_backoff_base_seconds, settings.job_backoff_max_seconds),
    )
    return Worker(
        queue=queue,
        handlers=build_handlers(pipeline),
        concurrency=settings.worker_concurrency,
        poll_interval=settings.worker_poll_interval_seconds,
        heartbeat_interval=settings.job_heartbeat_seconds,
        shutdown_timeout=settings.worker_shutdown_timeout_seconds,
        listen_dsn=settings.asyncpg_dsn if listen else None,
    )


async def run(settings: Settings) -> None:
    engine = create_engine(settings)
    embedder = build_embedder(settings)
    worker = build_worker(settings, create_sessionmaker(engine), embedder)

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, worker.stop)

    try:
        await embedder.warm_up()  # fail fast if the model cannot be loaded
        await worker.run()
    finally:
        await engine.dispose()


def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_format)
    asyncio.run(run(settings))


if __name__ == "__main__":
    main()

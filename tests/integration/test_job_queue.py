from __future__ import annotations

import asyncio
import random
import uuid
from datetime import UTC, datetime

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from rag_service.core.config import Settings
from rag_service.db.models import Collection, Document, Job
from rag_service.jobs.backoff import BackoffPolicy
from rag_service.jobs.handlers import Handler
from rag_service.jobs.queue import LEASE_EXPIRED_ERROR, ClaimedJob, JobQueue, enqueue
from rag_service.jobs.worker import NotificationListener, Worker

pytestmark = pytest.mark.integration

KIND = "test_job"


def make_queue(
    sessionmaker: async_sessionmaker[AsyncSession], *, lease_seconds: float = 30
) -> JobQueue:
    backoff = BackoffPolicy(base_seconds=10, max_seconds=60, rng=random.Random(0))
    return JobQueue(sessionmaker, lease_seconds=lease_seconds, backoff=backoff)


def make_worker(
    queue: JobQueue,
    handler: Handler,
    *,
    worker_id: str = "worker-a",
    heartbeat: float = 5,
    shutdown_timeout: float = 5,
) -> Worker:
    return Worker(
        queue=queue,
        handlers={KIND: handler},
        concurrency=4,
        poll_interval=0.05,
        heartbeat_interval=heartbeat,
        shutdown_timeout=shutdown_timeout,
        worker_id=worker_id,
    )


async def add_jobs(
    sessionmaker: async_sessionmaker[AsyncSession],
    count: int = 1,
    *,
    max_attempts: int = 3,
    with_document: bool = False,
) -> list[uuid.UUID]:
    async with sessionmaker() as session:
        document_id = None
        if with_document:
            collection = Collection(id=uuid.uuid4(), name=f"c-{uuid.uuid4().hex[:8]}")
            session.add(collection)
            await session.flush()
            document = Document(
                id=uuid.uuid4(),
                collection_id=collection.id,
                filename="doc.txt",
                content_type="text/plain",
                size_bytes=1,
                sha256=uuid.uuid4().hex,
                status="pending",
                chunk_count=0,
            )
            session.add(document)
            await session.flush()
            document_id = document.id
        jobs = [
            await enqueue(session, kind=KIND, max_attempts=max_attempts, document_id=document_id)
            for _ in range(count)
        ]
        await session.commit()
        return [job.id for job in jobs]


async def load(
    sessionmaker: async_sessionmaker[AsyncSession], model: type, id_: uuid.UUID
) -> object:
    async with sessionmaker() as session:
        return await session.get(model, id_)


async def make_due(sessionmaker: async_sessionmaker[AsyncSession]) -> None:
    async with sessionmaker() as session, session.begin():
        await session.execute(text("UPDATE jobs SET run_after = now() WHERE status = 'queued'"))


async def test_failing_job_retries_with_backoff_then_fails(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    [job_id] = await add_jobs(sessionmaker, max_attempts=3, with_document=True)
    calls = 0

    async def always_fails(job: ClaimedJob) -> None:
        nonlocal calls
        calls += 1
        raise RuntimeError(f"boom {calls}")

    worker = make_worker(make_queue(sessionmaker), always_fails)

    await worker.run_until_idle()
    job = await load(sessionmaker, Job, job_id)
    assert isinstance(job, Job)
    assert (job.status, job.attempts, job.last_error) == ("queued", 1, "RuntimeError: boom 1")
    delay = (job.run_after - datetime.now(UTC)).total_seconds()
    assert 3 <= delay <= 10, "first retry waits between base/2 and base seconds"
    document = await load(sessionmaker, Document, job.document_id)  # type: ignore[arg-type]
    assert isinstance(document, Document)
    assert document.status == "pending"

    await worker.run_until_idle()  # not due yet: nothing happens
    assert calls == 1

    for _ in range(2):
        await make_due(sessionmaker)
        await worker.run_until_idle()

    job = await load(sessionmaker, Job, job_id)
    assert isinstance(job, Job)
    assert (job.status, job.attempts, job.last_error) == ("failed", 3, "RuntimeError: boom 3")
    assert job.locked_by is None
    document = await load(sessionmaker, Document, job.document_id)  # type: ignore[arg-type]
    assert isinstance(document, Document)
    assert (document.status, document.error) == ("failed", "RuntimeError: boom 3")


async def test_concurrent_claimers_never_get_the_same_job(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    job_ids = await add_jobs(sessionmaker, 40)
    queue = make_queue(sessionmaker)

    async def drain(worker_id: str) -> list[uuid.UUID]:
        claimed = []
        while (job := await queue.claim(worker_id)) is not None:
            claimed.append(job.id)
            await asyncio.sleep(0)
        return claimed

    results = await asyncio.gather(*(drain(f"w{i}") for i in range(8)))
    claimed = [job_id for result in results for job_id in result]
    assert len(claimed) == len(set(claimed)), "a job was claimed twice"
    assert set(claimed) == set(job_ids)
    assert sum(1 for result in results if result) > 1, "work should spread across claimers"


async def test_expired_lease_is_reclaimed_by_another_worker(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    [job_id] = await add_jobs(sessionmaker)
    queue = make_queue(sessionmaker)

    crashed = await queue.claim("worker-a")
    assert crashed is not None
    assert await queue.claim("worker-b") is None  # leased: invisible to others

    async with sessionmaker() as session, session.begin():
        await session.execute(
            text("UPDATE jobs SET locked_until = now() - interval '1 second' WHERE id = :id"),
            {"id": job_id},
        )

    reclaimed = await queue.claim("worker-b")
    assert reclaimed is not None
    assert (reclaimed.id, reclaimed.attempts) == (job_id, 2)
    # The original worker has lost the lease: it can neither extend nor finish the job.
    assert not await queue.heartbeat(crashed, "worker-a")
    assert not await queue.complete(crashed, "worker-a")
    assert await queue.fail(crashed, "worker-a", "late failure") == "lease_lost"
    assert await queue.complete(reclaimed, "worker-b")
    job = await load(sessionmaker, Job, job_id)
    assert isinstance(job, Job)
    assert job.status == "succeeded"


async def test_reaper_fails_jobs_whose_last_attempt_expired(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    [job_id] = await add_jobs(sessionmaker, max_attempts=1, with_document=True)
    queue = make_queue(sessionmaker)
    assert await queue.claim("worker-a") is not None
    async with sessionmaker() as session, session.begin():
        await session.execute(text("UPDATE jobs SET locked_until = now() - interval '1 second'"))

    assert await queue.claim("worker-b") is None  # no attempts left: not reclaimable
    assert await queue.reap_expired() == 1
    job = await load(sessionmaker, Job, job_id)
    assert isinstance(job, Job)
    assert (job.status, job.last_error) == ("failed", LEASE_EXPIRED_ERROR)
    document = await load(sessionmaker, Document, job.document_id)  # type: ignore[arg-type]
    assert isinstance(document, Document)
    assert document.status == "failed"


async def test_heartbeat_keeps_a_long_job_leased(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    [job_id] = await add_jobs(sessionmaker)
    queue = make_queue(sessionmaker, lease_seconds=0.6)
    started = asyncio.Event()

    async def slow(job: ClaimedJob) -> None:
        started.set()
        await asyncio.sleep(1.5)  # well past the 0.6 s lease

    worker = make_worker(queue, slow, heartbeat=0.15)
    run = asyncio.create_task(worker.run_until_idle())
    await started.wait()
    for _ in range(4):
        await asyncio.sleep(0.3)
        assert await queue.claim("thief") is None, "lease expired despite heartbeats"
    await run
    job = await load(sessionmaker, Job, job_id)
    assert isinstance(job, Job)
    assert (job.status, job.attempts) == ("succeeded", 1)


async def test_lost_lease_cancels_the_handler(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    await add_jobs(sessionmaker)
    queue = make_queue(sessionmaker)
    cancelled = asyncio.Event()

    async def stuck(job: ClaimedJob) -> None:
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            cancelled.set()
            raise

    worker = make_worker(queue, stuck, heartbeat=0.1)
    run = asyncio.create_task(worker.run_until_idle())
    await asyncio.sleep(0.05)
    async with sessionmaker() as session, session.begin():  # another worker steals the job
        await session.execute(text("UPDATE jobs SET locked_by = 'someone-else'"))
    await asyncio.wait_for(run, timeout=5)
    assert cancelled.is_set()


async def test_shutdown_hands_unfinished_jobs_back(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    [job_id] = await add_jobs(sessionmaker, with_document=True)
    started = asyncio.Event()

    async def never_finishes(job: ClaimedJob) -> None:
        started.set()
        await asyncio.Event().wait()

    worker = make_worker(make_queue(sessionmaker), never_finishes, shutdown_timeout=0.2)
    run = asyncio.create_task(worker.run())
    await asyncio.wait_for(started.wait(), timeout=5)
    worker.stop()
    await asyncio.wait_for(run, timeout=5)

    job = await load(sessionmaker, Job, job_id)
    assert isinstance(job, Job)
    assert (job.status, job.attempts, job.locked_by) == ("queued", 0, None)


async def test_worker_finishes_in_flight_jobs_on_graceful_stop(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    [job_id] = await add_jobs(sessionmaker)
    started = asyncio.Event()

    async def short(job: ClaimedJob) -> None:
        started.set()
        await asyncio.sleep(0.2)

    worker = make_worker(make_queue(sessionmaker), short, shutdown_timeout=5)
    run = asyncio.create_task(worker.run())
    await asyncio.wait_for(started.wait(), timeout=5)
    worker.stop()
    await asyncio.wait_for(run, timeout=5)
    job = await load(sessionmaker, Job, job_id)
    assert isinstance(job, Job)
    assert job.status == "succeeded"


async def test_enqueue_notifies_listeners_on_commit(
    settings: Settings, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    woke = asyncio.Event()
    listener = NotificationListener(settings.asyncpg_dsn, woke)
    await listener.ensure_connected()
    assert listener.connected
    try:
        async with sessionmaker() as session:
            await enqueue(session, kind=KIND, max_attempts=1)
            await asyncio.sleep(0.1)
            assert not woke.is_set(), "NOTIFY must not be delivered before commit"
            await session.commit()
        await asyncio.wait_for(woke.wait(), timeout=5)
    finally:
        await listener.close()


async def test_unknown_job_kind_fails_permanently(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    async with sessionmaker() as session:
        job = await enqueue(session, kind="mystery", max_attempts=5)
        await session.commit()

    async def unused(job: ClaimedJob) -> None:
        raise AssertionError

    await make_worker(make_queue(sessionmaker), unused).run_until_idle()
    stored = await load(sessionmaker, Job, job.id)
    assert isinstance(stored, Job)
    assert (stored.status, stored.attempts) == ("failed", 1)

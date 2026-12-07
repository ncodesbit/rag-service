"""Job worker: claims jobs, runs handlers concurrently, keeps leases alive, shuts down cleanly."""

from __future__ import annotations

import asyncio
import contextlib
import os
import socket
import uuid
from typing import TYPE_CHECKING, Any

import asyncpg
import structlog

from rag_service.jobs.handlers import PermanentJobError
from rag_service.jobs.queue import NOTIFY_CHANNEL

if TYPE_CHECKING:
    from collections.abc import Mapping

    from rag_service.jobs.handlers import Handler
    from rag_service.jobs.queue import ClaimedJob, JobQueue

logger = structlog.get_logger(__name__)


def default_worker_id() -> str:
    return f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex[:6]}"


class NotificationListener:
    """LISTENs on the job channel over a dedicated asyncpg connection.

    The listener is an optimisation: if it cannot connect, or the connection drops, the worker
    keeps working by polling, and the listener reconnects on the next loop iteration.
    """

    def __init__(self, dsn: str, on_notify: asyncio.Event) -> None:
        self._dsn = dsn
        self._event = on_notify
        self._connection: Any = None

    @property
    def connected(self) -> bool:
        return self._connection is not None and not self._connection.is_closed()

    async def ensure_connected(self) -> None:
        if self.connected:
            return
        await self.close()
        try:
            connection = await asyncpg.connect(self._dsn, timeout=5)
            await connection.add_listener(NOTIFY_CHANNEL, self._on_notification)
        except (OSError, TimeoutError, asyncpg.PostgresError) as exc:
            logger.warning("worker.listen_unavailable", error=type(exc).__name__)
            return
        self._connection = connection
        logger.info("worker.listening", channel=NOTIFY_CHANNEL)

    async def close(self) -> None:
        connection, self._connection = self._connection, None
        if connection is not None and not connection.is_closed():
            with contextlib.suppress(Exception):
                await connection.close(timeout=5)

    def _on_notification(self, *_args: object) -> None:
        self._event.set()


class Worker:
    def __init__(
        self,
        *,
        queue: JobQueue,
        handlers: Mapping[str, Handler],
        concurrency: int,
        poll_interval: float,
        heartbeat_interval: float,
        shutdown_timeout: float,
        listen_dsn: str | None = None,
        worker_id: str | None = None,
    ) -> None:
        self.worker_id = worker_id or default_worker_id()
        self._queue = queue
        self._handlers = dict(handlers)
        self._concurrency = concurrency
        self._poll_interval = poll_interval
        self._heartbeat_interval = heartbeat_interval
        self._shutdown_timeout = shutdown_timeout
        self._wakeup = asyncio.Event()
        self._stopping = asyncio.Event()
        self._listener = NotificationListener(listen_dsn, self._wakeup) if listen_dsn else None
        self._tasks: set[asyncio.Task[None]] = set()
        self._log = logger.bind(worker_id=self.worker_id)

    def stop(self) -> None:
        """Stop claiming new jobs; `run` returns once in-flight jobs finish (or time out)."""
        if not self._stopping.is_set():
            self._log.info("worker.stopping", in_flight=len(self._tasks))
        self._stopping.set()
        self._wakeup.set()

    async def run(self) -> None:
        self._log.info("worker.started", concurrency=self._concurrency)
        try:
            while not self._stopping.is_set():
                # Clear before claiming: a notification that arrives while we claim must
                # still wake the wait below, or a fresh job would sit until the next poll.
                self._wakeup.clear()
                try:
                    if self._listener is not None:
                        await self._listener.ensure_connected()
                    await self._queue.reap_expired()
                    await self._fill_slots()
                except Exception:  # noqa: BLE001 - keep the loop alive through DB blips
                    self._log.exception("worker.loop_error")
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(self._wakeup.wait(), timeout=self._poll_interval)
        finally:
            await self._drain()
            if self._listener is not None:
                await self._listener.close()
            self._log.info("worker.stopped")

    async def run_until_idle(self) -> None:
        """Process jobs until none are claimable right now. Used by tests and the eval script."""
        await self._queue.reap_expired()
        await self._fill_slots()
        while self._tasks:
            await asyncio.wait(set(self._tasks), return_when=asyncio.FIRST_COMPLETED)
            await self._fill_slots()

    async def _fill_slots(self) -> None:
        while len(self._tasks) < self._concurrency and not self._stopping.is_set():
            job = await self._queue.claim(self.worker_id)
            if job is None:
                return
            task = asyncio.create_task(self._execute(job), name=f"job-{job.id}")
            self._tasks.add(task)
            task.add_done_callback(self._on_task_done)

    def _on_task_done(self, task: asyncio.Task[None]) -> None:
        self._tasks.discard(task)
        self._wakeup.set()  # a slot is free: look for more work

    async def _drain(self) -> None:
        if not self._tasks:
            return
        self._log.info("worker.draining", in_flight=len(self._tasks))
        _, pending = await asyncio.wait(set(self._tasks), timeout=self._shutdown_timeout)
        for task in pending:
            task.cancel()  # _execute releases the job back to the queue
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

    async def _execute(self, job: ClaimedJob) -> None:
        log = self._log.bind(job_id=str(job.id), kind=job.kind, attempt=job.attempts)
        handler = self._handlers.get(job.kind)
        if handler is None:
            await self._queue.fail(
                job, self.worker_id, f"Unknown job kind {job.kind!r}", permanent=True
            )
            log.error("job.unknown_kind")
            return

        log.info("job.started")
        lease_lost = asyncio.Event()
        work = asyncio.create_task(handler(job))
        keeper = asyncio.create_task(self._keep_lease(job, work, lease_lost))
        try:
            await work
        except asyncio.CancelledError:
            if lease_lost.is_set():
                log.warning("job.abandoned", reason="lease lost")
                return
            work.cancel()
            released = await self._queue.release(job, self.worker_id)
            log.warning("job.interrupted", released=released)
            raise
        except PermanentJobError as exc:
            outcome = await self._queue.fail(job, self.worker_id, str(exc), permanent=True)
            log.warning("job.failed", error=str(exc), outcome=outcome)
        except Exception as exc:
            outcome = await self._queue.fail(job, self.worker_id, _describe(exc))
            log.warning("job.failed", error=_describe(exc), outcome=outcome, exc_info=True)
        else:
            if await self._queue.complete(job, self.worker_id):
                log.info("job.succeeded")
            else:
                log.warning("job.completed_without_lease")
        finally:
            keeper.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await keeper

    async def _keep_lease(
        self, job: ClaimedJob, work: asyncio.Task[None], lease_lost: asyncio.Event
    ) -> None:
        while True:
            await asyncio.sleep(self._heartbeat_interval)
            try:
                alive = await self._queue.heartbeat(job, self.worker_id)
            except Exception:  # noqa: BLE001
                # Transient DB trouble: keep trying until the lease actually expires.
                self._log.warning("job.heartbeat_failed", job_id=str(job.id), exc_info=True)
                continue
            if not alive:
                lease_lost.set()
                work.cancel()
                return


def _describe(exc: BaseException) -> str:
    message = str(exc)
    return f"{type(exc).__name__}: {message}" if message else type(exc).__name__

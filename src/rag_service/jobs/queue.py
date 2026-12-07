"""Durable job queue on PostgreSQL.

Design:
- A job is claimed with `UPDATE ... WHERE id = (SELECT ... FOR UPDATE SKIP LOCKED LIMIT 1)`.
  Concurrent claimers skip rows another transaction has locked, so each job goes to exactly
  one worker without a global lock, and the claim is a single round trip.
- A claimed job carries a lease (`locked_by`, `locked_until`). The worker extends it with a
  heartbeat while the handler runs. If a worker dies, its lease expires and the job becomes
  claimable again; a job whose final attempt expired is failed by `reap_expired`.
- Every state change after the claim is conditional on `locked_by = <this worker>`, so a
  worker that lost its lease cannot overwrite the result of the worker that took over.
- Enqueueing issues `NOTIFY` in the caller's transaction. Postgres delivers it on commit,
  which wakes idle workers immediately; workers also poll, so a lost notification only
  costs latency.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import structlog
from sqlalchemy import func, select, text

from rag_service.db.models import DocumentStatus, Job, JobStatus

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

    from rag_service.jobs.backoff import BackoffPolicy

logger = structlog.get_logger(__name__)

NOTIFY_CHANNEL = "rag_jobs"
MAX_ERROR_LENGTH = 2000

FailureOutcome = Literal["retry_scheduled", "failed", "lease_lost"]


@dataclass(frozen=True, slots=True)
class ClaimedJob:
    id: uuid.UUID
    kind: str
    payload: dict[str, Any]
    document_id: uuid.UUID | None
    attempts: int
    max_attempts: int


async def enqueue(
    session: AsyncSession,
    *,
    kind: str,
    max_attempts: int,
    document_id: uuid.UUID | None = None,
    payload: dict[str, Any] | None = None,
) -> Job:
    """Add a job in the caller's transaction; workers are notified when it commits."""
    job = Job(
        kind=kind,
        status=JobStatus.QUEUED.value,
        payload=payload or {},
        document_id=document_id,
        attempts=0,
        max_attempts=max_attempts,
    )
    session.add(job)
    await session.flush()
    await session.execute(select(func.pg_notify(NOTIFY_CHANNEL, str(job.id))))
    return job


_CLAIM = text(
    """
    UPDATE jobs
    SET status = 'running',
        attempts = attempts + 1,
        locked_by = :worker_id,
        locked_until = now() + make_interval(secs => :lease_seconds),
        updated_at = now()
    WHERE id = (
        SELECT id FROM jobs
        WHERE (status = 'queued' AND run_after <= now())
           OR (status = 'running' AND locked_until < now() AND attempts < max_attempts)
        ORDER BY run_after, created_at
        FOR UPDATE SKIP LOCKED
        LIMIT 1
    )
    RETURNING id, kind, payload, document_id, attempts, max_attempts
    """
)

_HEARTBEAT = text(
    """
    UPDATE jobs
    SET locked_until = now() + make_interval(secs => :lease_seconds), updated_at = now()
    WHERE id = :job_id AND status = 'running' AND locked_by = :worker_id
    RETURNING id
    """
)

_COMPLETE = text(
    """
    UPDATE jobs
    SET status = 'succeeded', locked_by = NULL, locked_until = NULL, last_error = NULL,
        updated_at = now()
    WHERE id = :job_id AND status = 'running' AND locked_by = :worker_id
    RETURNING id
    """
)

_FAIL = text(
    """
    UPDATE jobs
    SET status = 'failed', last_error = :error, locked_by = NULL, locked_until = NULL,
        updated_at = now()
    WHERE id = :job_id AND status = 'running' AND locked_by = :worker_id
    RETURNING document_id
    """
)

_RETRY = text(
    """
    UPDATE jobs
    SET status = 'queued', last_error = :error, locked_by = NULL, locked_until = NULL,
        run_after = now() + make_interval(secs => :delay_seconds), updated_at = now()
    WHERE id = :job_id AND status = 'running' AND locked_by = :worker_id
    RETURNING document_id
    """
)

_RELEASE = text(
    """
    UPDATE jobs
    SET status = 'queued', attempts = greatest(attempts - 1, 0), locked_by = NULL,
        locked_until = NULL, run_after = now(), updated_at = now()
    WHERE id = :job_id AND status = 'running' AND locked_by = :worker_id
    RETURNING document_id
    """
)

_REAP = text(
    """
    UPDATE jobs
    SET status = 'failed', last_error = :error, locked_by = NULL, locked_until = NULL,
        updated_at = now()
    WHERE status = 'running' AND locked_until < now() AND attempts >= max_attempts
    RETURNING id, document_id
    """
)

_SET_DOCUMENT_STATUS = text(
    """
    UPDATE documents SET status = :status, error = :error, updated_at = now()
    WHERE id = :document_id
    """
)

LEASE_EXPIRED_ERROR = "Worker lease expired during the final attempt (worker crashed or stalled)"


class JobQueue:
    def __init__(
        self,
        sessionmaker: async_sessionmaker[AsyncSession],
        *,
        lease_seconds: float,
        backoff: BackoffPolicy,
    ) -> None:
        self._sessionmaker = sessionmaker
        self._lease_seconds = lease_seconds
        self._backoff = backoff

    async def claim(self, worker_id: str) -> ClaimedJob | None:
        async with self._sessionmaker() as session, session.begin():
            row = (
                await session.execute(
                    _CLAIM, {"worker_id": worker_id, "lease_seconds": self._lease_seconds}
                )
            ).one_or_none()
        if row is None:
            return None
        return ClaimedJob(
            id=row.id,
            kind=row.kind,
            payload=dict(row.payload),
            document_id=row.document_id,
            attempts=row.attempts,
            max_attempts=row.max_attempts,
        )

    async def heartbeat(self, job: ClaimedJob, worker_id: str) -> bool:
        """Extend the lease. False means the lease was lost to another worker."""
        params = {"job_id": job.id, "worker_id": worker_id, "lease_seconds": self._lease_seconds}
        async with self._sessionmaker() as session, session.begin():
            return (await session.execute(_HEARTBEAT, params)).one_or_none() is not None

    async def complete(self, job: ClaimedJob, worker_id: str) -> bool:
        async with self._sessionmaker() as session, session.begin():
            row = (
                await session.execute(_COMPLETE, {"job_id": job.id, "worker_id": worker_id})
            ).one_or_none()
        return row is not None

    async def fail(
        self, job: ClaimedJob, worker_id: str, error: str, *, permanent: bool = False
    ) -> FailureOutcome:
        """Record a failed attempt: schedule a retry, or fail the job (and its document)."""
        error = error[:MAX_ERROR_LENGTH]
        params: dict[str, Any] = {"job_id": job.id, "worker_id": worker_id, "error": error}
        terminal = permanent or job.attempts >= job.max_attempts
        async with self._sessionmaker() as session, session.begin():
            if terminal:
                row = (await session.execute(_FAIL, params)).one_or_none()
                document_status, document_error = DocumentStatus.FAILED, error
            else:
                params["delay_seconds"] = self._backoff.delay(job.attempts)
                row = (await session.execute(_RETRY, params)).one_or_none()
                document_status, document_error = DocumentStatus.PENDING, None
            if row is None:
                return "lease_lost"
            if row.document_id is not None:
                await _set_document_status(
                    session, row.document_id, document_status, document_error
                )
        return "failed" if terminal else "retry_scheduled"

    async def release(self, job: ClaimedJob, worker_id: str) -> bool:
        """Hand an unfinished job back without consuming an attempt (graceful shutdown)."""
        async with self._sessionmaker() as session, session.begin():
            row = (
                await session.execute(_RELEASE, {"job_id": job.id, "worker_id": worker_id})
            ).one_or_none()
            if row is not None and row.document_id is not None:
                await _set_document_status(session, row.document_id, DocumentStatus.PENDING, None)
        return row is not None

    async def reap_expired(self) -> int:
        """Fail jobs whose lease expired with no attempts left. Returns how many were reaped."""
        async with self._sessionmaker() as session, session.begin():
            rows = (await session.execute(_REAP, {"error": LEASE_EXPIRED_ERROR})).all()
            for row in rows:
                if row.document_id is not None:
                    await _set_document_status(
                        session, row.document_id, DocumentStatus.FAILED, LEASE_EXPIRED_ERROR
                    )
        for row in rows:
            logger.warning("job.reaped", job_id=str(row.id))
        return len(rows)


async def _set_document_status(
    session: AsyncSession,
    document_id: uuid.UUID,
    status: DocumentStatus,
    error: str | None,
) -> None:
    await session.execute(
        _SET_DOCUMENT_STATUS,
        {"document_id": document_id, "status": status.value, "error": error},
    )

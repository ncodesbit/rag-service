"""Document and job use cases."""

from __future__ import annotations

import hashlib
import re
import uuid
from pathlib import PurePosixPath, PureWindowsPath
from typing import TYPE_CHECKING

from sqlalchemy import delete, select
from sqlalchemy.exc import IntegrityError

from rag_service.core.errors import (
    DuplicateDocumentError,
    NotFoundError,
    PayloadTooLargeError,
    UnsupportedMediaTypeError,
    ValidationFailedError,
)
from rag_service.db.models import Collection, Document, DocumentContent, DocumentStatus, Job
from rag_service.ingestion.formats import SUPPORTED_EXTENSIONS, detect_format
from rag_service.jobs.handlers import INGEST_DOCUMENT
from rag_service.jobs.queue import enqueue

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

_UNSAFE_FILENAME_CHARS = re.compile(r"[\x00-\x1f\x7f]")
MAX_FILENAME_LENGTH = 255


class DocumentService:
    def __init__(
        self, session: AsyncSession, *, max_upload_bytes: int, job_max_attempts: int
    ) -> None:
        self._session = session
        self._max_upload_bytes = max_upload_bytes
        self._job_max_attempts = job_max_attempts

    async def upload(
        self,
        collection_id: uuid.UUID,
        *,
        filename: str | None,
        content_type: str | None,
        data: bytes,
    ) -> tuple[Document, Job]:
        """Store the upload and enqueue its ingestion job in one transaction."""
        if await self._session.get(Collection, collection_id) is None:
            raise NotFoundError("Collection not found")
        fmt = detect_format(filename, content_type)
        if fmt is None:
            raise UnsupportedMediaTypeError(
                f"Unsupported file type; accepted extensions: {', '.join(SUPPORTED_EXTENSIONS)}"
            )
        if len(data) > self._max_upload_bytes:
            raise PayloadTooLargeError(f"File exceeds the {self._max_upload_bytes}-byte limit")
        if not data:
            raise ValidationFailedError("File is empty")

        digest = hashlib.sha256(data).hexdigest()
        if existing := await self._find_duplicate(collection_id, digest):
            raise DuplicateDocumentError(str(existing))

        document = Document(
            id=uuid.uuid4(),
            collection_id=collection_id,
            filename=clean_filename(filename),
            content_type=fmt.value,
            size_bytes=len(data),
            sha256=digest,
            status=DocumentStatus.PENDING.value,
            chunk_count=0,
        )
        try:
            self._session.add(document)
            await self._session.flush()  # parent row first: the content and job reference it
            self._session.add(DocumentContent(document_id=document.id, data=data))
            job = await enqueue(
                self._session,
                kind=INGEST_DOCUMENT,
                document_id=document.id,
                max_attempts=self._job_max_attempts,
            )
            await self._session.commit()
        except IntegrityError:
            # Lost a race with a concurrent upload of the same bytes.
            await self._session.rollback()
            if existing := await self._find_duplicate(collection_id, digest):
                raise DuplicateDocumentError(str(existing)) from None
            raise
        return document, job

    async def list(self, collection_id: uuid.UUID) -> list[Document]:
        if await self._session.get(Collection, collection_id) is None:
            raise NotFoundError("Collection not found")
        stmt = (
            select(Document)
            .where(Document.collection_id == collection_id)
            .order_by(Document.created_at.desc(), Document.id)
        )
        return list((await self._session.scalars(stmt)).all())

    async def get(self, document_id: uuid.UUID) -> Document:
        document = await self._session.get(Document, document_id)
        if document is None:
            raise NotFoundError("Document not found")
        return document

    async def delete(self, document_id: uuid.UUID) -> None:
        result = await self._session.execute(
            delete(Document).where(Document.id == document_id).returning(Document.id)
        )
        if result.one_or_none() is None:
            await self._session.rollback()
            raise NotFoundError("Document not found")
        await self._session.commit()

    async def get_job(self, job_id: uuid.UUID) -> Job:
        job = await self._session.get(Job, job_id)
        if job is None:
            raise NotFoundError("Job not found")
        return job

    async def _find_duplicate(self, collection_id: uuid.UUID, digest: str) -> uuid.UUID | None:
        return await self._session.scalar(
            select(Document.id).where(
                Document.collection_id == collection_id, Document.sha256 == digest
            )
        )


def clean_filename(filename: str | None) -> str:
    """Keep only the base name (clients sometimes send paths) without control characters."""
    if not filename:
        return "document"
    name = PureWindowsPath(PurePosixPath(filename).name).name
    name = _UNSAFE_FILENAME_CHARS.sub("", name).strip()
    if len(name) > MAX_FILENAME_LENGTH:
        stem, dot, suffix = name.rpartition(".")
        if dot and len(suffix) < 16:
            name = stem[: MAX_FILENAME_LENGTH - len(suffix) - 1] + "." + suffix
        else:
            name = name[:MAX_FILENAME_LENGTH]
    return name or "document"

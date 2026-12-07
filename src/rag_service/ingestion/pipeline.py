"""Document ingestion: extract -> chunk -> embed -> replace chunks -> mark ready.

The pipeline is idempotent: re-running it for a document replaces that document's chunks in
a single transaction, so a retried or duplicated job converges to the same state.
"""

from __future__ import annotations

import asyncio
import uuid
from itertools import batched
from typing import TYPE_CHECKING

import structlog
from sqlalchemy import delete, insert, select, update

from rag_service.db.models import Chunk, Document, DocumentContent, DocumentStatus
from rag_service.ingestion.chunking import ChunkDraft, chunk_text
from rag_service.ingestion.extract import extract_text
from rag_service.ingestion.formats import DocumentFormat

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

    from rag_service.retrieval.embedders import Embedder

logger = structlog.get_logger(__name__)

_STRUCTURED_FORMATS = frozenset({DocumentFormat.MARKDOWN, DocumentFormat.HTML})


class IngestionPipeline:
    def __init__(
        self,
        sessionmaker: async_sessionmaker[AsyncSession],
        embedder: Embedder,
        *,
        chunk_size: int,
        chunk_overlap: int,
        embed_batch_size: int,
    ) -> None:
        self._sessionmaker = sessionmaker
        self._embedder = embedder
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap
        self._embed_batch_size = embed_batch_size

    async def ingest(self, document_id: uuid.UUID) -> int | None:
        """Ingest one document. Returns the chunk count, or None if the document is gone."""
        log = logger.bind(document_id=str(document_id))
        loaded = await self._start(document_id)
        if loaded is None:
            log.info("ingest.skipped", reason="document deleted")
            return None
        collection_id, fmt, data = loaded

        text = await asyncio.to_thread(extract_text, data, fmt)
        drafts = await asyncio.to_thread(
            chunk_text,
            text,
            markdown=fmt in _STRUCTURED_FORMATS,
            size=self._chunk_size,
            overlap=self._chunk_overlap,
        )
        embeddings: list[list[float]] = []
        for batch in batched(drafts, self._embed_batch_size):
            embeddings.extend(
                await self._embedder.embed_documents([embedding_input(d) for d in batch])
            )

        stored = await self._replace_chunks(document_id, collection_id, drafts, embeddings)
        if not stored:
            log.info("ingest.skipped", reason="document deleted during ingestion")
            return None
        log.info("ingest.completed", chunks=len(drafts), characters=len(text))
        return len(drafts)

    async def _start(
        self, document_id: uuid.UUID
    ) -> tuple[uuid.UUID, DocumentFormat, bytes] | None:
        async with self._sessionmaker() as session, session.begin():
            row = (
                await session.execute(
                    select(Document, DocumentContent.data)
                    .join(DocumentContent, DocumentContent.document_id == Document.id)
                    .where(Document.id == document_id)
                    .with_for_update(of=Document)
                )
            ).one_or_none()
            if row is None:
                return None
            document, data = row
            document.status = DocumentStatus.PROCESSING.value
            document.error = None
            return document.collection_id, DocumentFormat(document.content_type), data

    async def _replace_chunks(
        self,
        document_id: uuid.UUID,
        collection_id: uuid.UUID,
        drafts: list[ChunkDraft],
        embeddings: list[list[float]],
    ) -> bool:
        async with self._sessionmaker() as session, session.begin():
            # Lock the document so a concurrent delete waits for us (or we see it gone).
            locked = await session.scalar(
                select(Document.id).where(Document.id == document_id).with_for_update()
            )
            if locked is None:
                return False
            await session.execute(delete(Chunk).where(Chunk.document_id == document_id))
            if drafts:
                await session.execute(
                    insert(Chunk),
                    [
                        {
                            "id": uuid.uuid4(),
                            "document_id": document_id,
                            "collection_id": collection_id,
                            "ordinal": draft.ordinal,
                            "heading": draft.heading,
                            "text": draft.text,
                            "embedding": embedding,
                        }
                        for draft, embedding in zip(drafts, embeddings, strict=True)
                    ],
                )
            await session.execute(
                update(Document)
                .where(Document.id == document_id)
                .values(status=DocumentStatus.READY.value, chunk_count=len(drafts), error=None)
            )
        return True


def embedding_input(draft: ChunkDraft) -> str:
    """Text that gets embedded: the heading path gives the passage its context."""
    return f"{draft.heading}\n\n{draft.text}" if draft.heading else draft.text

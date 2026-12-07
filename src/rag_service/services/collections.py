"""Collection use cases."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any

from sqlalchemy import delete, func, select
from sqlalchemy.exc import IntegrityError

from rag_service.core.errors import DuplicateCollectionError, NotFoundError
from rag_service.db.models import Collection, Document

if TYPE_CHECKING:
    from sqlalchemy import Select
    from sqlalchemy.ext.asyncio import AsyncSession


@dataclass(frozen=True, slots=True)
class CollectionSummary:
    id: uuid.UUID
    name: str
    description: str | None
    document_count: int
    chunk_count: int
    created_at: datetime
    updated_at: datetime


class CollectionService:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create(self, name: str, description: str | None) -> CollectionSummary:
        collection = Collection(id=uuid.uuid4(), name=name, description=description)
        self._session.add(collection)
        try:
            await self._session.commit()
        except IntegrityError as exc:
            await self._session.rollback()
            raise DuplicateCollectionError(f"A collection named {name!r} already exists") from exc
        return _summary(collection, 0, 0)

    async def list(self) -> list[CollectionSummary]:
        stmt = _summary_query().order_by(Collection.created_at.desc(), Collection.id)
        rows = (await self._session.execute(stmt)).all()
        return [_summary(*row) for row in rows]

    async def get(self, collection_id: uuid.UUID) -> CollectionSummary:
        row = (
            await self._session.execute(_summary_query().where(Collection.id == collection_id))
        ).one_or_none()
        if row is None:
            raise NotFoundError("Collection not found")
        return _summary(*row)

    async def require(self, collection_id: uuid.UUID) -> Collection:
        collection = await self._session.get(Collection, collection_id)
        if collection is None:
            raise NotFoundError("Collection not found")
        return collection

    async def delete(self, collection_id: uuid.UUID) -> None:
        # Documents, contents, chunks and jobs go with it via ON DELETE CASCADE.
        result = await self._session.execute(
            delete(Collection).where(Collection.id == collection_id).returning(Collection.id)
        )
        if result.one_or_none() is None:
            await self._session.rollback()
            raise NotFoundError("Collection not found")
        await self._session.commit()


def _summary_query() -> Select[Collection, Any, Any]:
    stats = (
        select(
            Document.collection_id,
            func.count().label("document_count"),
            func.sum(Document.chunk_count).label("chunk_count"),
        )
        .group_by(Document.collection_id)
        .subquery()
    )
    return select(
        Collection,
        func.coalesce(stats.c.document_count, 0),
        func.coalesce(stats.c.chunk_count, 0),
    ).outerjoin(stats, stats.c.collection_id == Collection.id)


def _summary(collection: Collection, document_count: int, chunk_count: int) -> CollectionSummary:
    return CollectionSummary(
        id=collection.id,
        name=collection.name,
        description=collection.description,
        document_count=int(document_count),
        chunk_count=int(chunk_count),
        created_at=collection.created_at,
        updated_at=collection.updated_at,
    )

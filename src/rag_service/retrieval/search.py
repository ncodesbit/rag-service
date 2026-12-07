"""Keyword, vector and hybrid retrieval over a collection's chunks."""

from __future__ import annotations

import asyncio
import re
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from sqlalchemy import func, literal_column, select, text

from rag_service.db.models import Chunk, Document
from rag_service.retrieval.fusion import reciprocal_rank_fusion

if TYPE_CHECKING:
    from sqlalchemy import Row
    from sqlalchemy.ext.asyncio import AsyncSession

    from rag_service.retrieval.embedders import Embedder

SearchMode = Literal["hybrid", "vector", "keyword"]

_WORD = re.compile(r"\w+")


def keyword_query(query: str) -> str:
    """Rewrite free text as an OR query for `websearch_to_tsquery`.

    `websearch_to_tsquery` ANDs bare terms, so a natural-language question only matches chunks
    that contain every one of its words and usually matches nothing. Joining the words with
    `or` keeps any chunk that shares a term and leaves ordering to `ts_rank_cd`, which rewards
    chunks matching more of the terms close together. Stop words are dropped by Postgres.
    """
    terms = dict.fromkeys(word.lower() for word in _WORD.findall(query))
    terms.pop("or", None)  # would be read as the operator
    return " or ".join(terms)


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    filename: str
    ordinal: int
    heading: str | None
    text: str
    score: float
    vector_rank: int | None
    keyword_rank: int | None


class VectorSearchTuning:
    """Per-transaction pgvector settings for HNSW queries.

    A collection filter is applied after the HNSW index scan, so a small collection in a large
    table can come back with fewer than `k` rows. pgvector >= 0.8 fixes this with iterative
    index scans; older versions reject the setting, so support is detected once per process.
    """

    def __init__(self, ef_search: int) -> None:
        self._ef_search = ef_search
        self._iterative_scan: bool | None = None
        self._lock = asyncio.Lock()

    async def apply(self, session: AsyncSession) -> None:
        if self._iterative_scan is None:
            async with self._lock:
                if self._iterative_scan is None:
                    self._iterative_scan = await _supports_iterative_scan(session)
        await session.execute(
            text("SELECT set_config('hnsw.ef_search', :value, true)"),
            {"value": str(self._ef_search)},
        )
        if self._iterative_scan:
            await session.execute(
                text("SELECT set_config('hnsw.iterative_scan', 'strict_order', true)")
            )


async def _supports_iterative_scan(session: AsyncSession) -> bool:
    version = await session.scalar(
        text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
    )
    if not version:
        return False
    parts = tuple(int(part) for part in str(version).split(".")[:2] if part.isdigit())
    return parts >= (0, 8)


class SearchService:
    def __init__(
        self,
        session: AsyncSession,
        embedder: Embedder,
        tuning: VectorSearchTuning,
        *,
        candidates: int,
        rrf_k: int,
    ) -> None:
        self._session = session
        self._embedder = embedder
        self._tuning = tuning
        self._candidates = candidates
        self._rrf_k = rrf_k

    async def search(
        self, collection_id: uuid.UUID, query: str, *, k: int, mode: SearchMode
    ) -> list[RetrievedChunk]:
        if mode == "keyword":
            rows = await self._keyword(collection_id, query, limit=k)
            return [_to_chunk(row, row.score, keyword_rank=i) for i, row in enumerate(rows, 1)]
        if mode == "vector":
            rows = await self._vector(collection_id, query, limit=k)
            return [_to_chunk(row, row.score, vector_rank=i) for i, row in enumerate(rows, 1)]
        return await self._hybrid(collection_id, query, k=k)

    async def _hybrid(
        self, collection_id: uuid.UUID, query: str, *, k: int
    ) -> list[RetrievedChunk]:
        limit = max(self._candidates, k)
        keyword_rows = await self._keyword(collection_id, query, limit=limit)
        vector_rows = await self._vector(collection_id, query, limit=limit)
        rows = {row.id: row for row in (*vector_rows, *keyword_rows)}
        fused = reciprocal_rank_fusion(
            [[row.id for row in vector_rows], [row.id for row in keyword_rows]], k=self._rrf_k
        )
        return [
            _to_chunk(
                rows[item.key], item.score, vector_rank=item.ranks[0], keyword_rank=item.ranks[1]
            )
            for item in fused[:k]
        ]

    async def _keyword(self, collection_id: uuid.UUID, query: str, *, limit: int) -> list[Row[Any]]:
        tsquery = func.websearch_to_tsquery(
            literal_column("'english'::regconfig"), keyword_query(query)
        )
        score = func.ts_rank_cd(Chunk.tsv, tsquery)
        stmt = (
            select(*_COLUMNS, score.label("score"))
            .join(Document, Document.id == Chunk.document_id)
            .where(Chunk.collection_id == collection_id, Chunk.tsv.bool_op("@@")(tsquery))
            .order_by(score.desc(), Chunk.id)
            .limit(limit)
        )
        return list((await self._session.execute(stmt)).all())

    async def _vector(self, collection_id: uuid.UUID, query: str, *, limit: int) -> list[Row[Any]]:
        embedding = await self._embedder.embed_query(query)
        await self._tuning.apply(self._session)
        distance = Chunk.embedding.cosine_distance(embedding)
        stmt = (
            select(*_COLUMNS, (1 - distance).label("score"))
            .join(Document, Document.id == Chunk.document_id)
            .where(Chunk.collection_id == collection_id)
            # Order by the bare distance expression so Postgres can use the HNSW index.
            .order_by(distance)
            .limit(limit)
        )
        return list((await self._session.execute(stmt)).all())


_COLUMNS = (
    Chunk.id,
    Chunk.document_id,
    Document.filename,
    Chunk.ordinal,
    Chunk.heading,
    Chunk.text,
)


def _to_chunk(
    row: Row[Any],
    score: float,
    *,
    vector_rank: int | None = None,
    keyword_rank: int | None = None,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=row.id,
        document_id=row.document_id,
        filename=row.filename,
        ordinal=row.ordinal,
        heading=row.heading,
        text=row.text,
        score=float(score),
        vector_rank=vector_rank,
        keyword_rank=keyword_rank,
    )

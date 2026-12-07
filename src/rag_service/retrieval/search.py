"""Keyword, vector and hybrid retrieval over a collection's chunks."""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from sqlalchemy import select, text

from rag_service.db.models import Chunk, Document
from rag_service.retrieval.fusion import reciprocal_rank_fusion

if TYPE_CHECKING:
    from sqlalchemy import Row
    from sqlalchemy.ext.asyncio import AsyncSession

    from rag_service.retrieval.embedders import Embedder

SearchMode = Literal["hybrid", "vector", "keyword"]

# Keyword ranking: each query term that a chunk contains adds the term's BM25 inverse document
# frequency, computed over the collection at query time. Postgres' built-in `ts_rank` and
# `ts_rank_cd` weigh every term equally, so with natural-language questions common words
# dominate; weighting by rarity lifted keyword nDCG@10 on SciFact from 0.43 to 0.66 (see
# README, "Evaluation"). Term frequency and chunk length are deliberately ignored: chunks are
# already length-bounded by the chunker.
#
# Terms come from `to_tsvector('english', query)`, so they are stemmed and stop words are gone,
# matching the stored `tsv` column. Each lexeme is matched as an exact tsquery term, so no
# user text is ever parsed as tsquery syntax.
#
# The query works like an inverted index: one GIN index scan per term fetches its posting list,
# whose length is the term's document frequency, and scores come from unnesting the lists. An
# aggregate inside a LATERAL subquery is never flattened into a join, so the planner cannot
# swap those index scans for matching every chunk against every term. (A plain join on
# `tsv @@ term` got that plan once statistics were fresh: 56 ms instead of 6 ms at the median
# on SciFact's 10,099 chunks.) Scores are summed in a fixed order so chunks matching the same
# terms tie exactly and fall back to id order.
_KEYWORD_SEARCH = text(
    """
    WITH terms AS (
        SELECT DISTINCT quote_literal(lexeme)::tsquery AS term
        FROM unnest(tsvector_to_array(to_tsvector('english', :query))) AS lexeme
    ),
    corpus AS (
        SELECT count(*)::float8 AS n FROM chunks WHERE collection_id = :collection_id
    ),
    postings AS MATERIALIZED (
        SELECT p.ids, ln((corpus.n - p.df + 0.5) / (p.df + 0.5) + 1) AS idf
        FROM terms t
        CROSS JOIN corpus
        CROSS JOIN LATERAL (
            SELECT array_agg(c.id) AS ids, count(*)::float8 AS df
            FROM chunks c
            WHERE c.collection_id = :collection_id AND c.tsv @@ t.term
        ) p
        WHERE p.df > 0
    ),
    ranked AS (
        SELECT matched.id, sum(p.idf ORDER BY p.idf) AS score
        FROM postings p
        CROSS JOIN LATERAL unnest(p.ids) AS matched(id)
        GROUP BY matched.id
        ORDER BY score DESC, matched.id
        LIMIT :limit
    )
    SELECT c.id, c.document_id, d.filename, c.ordinal, c.heading, c.text, r.score
    FROM ranked r
    JOIN chunks c ON c.id = r.id
    JOIN documents d ON d.id = c.document_id
    ORDER BY r.score DESC, c.id
    """
)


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
        params = {"collection_id": collection_id, "query": query, "limit": limit}
        return list((await self._session.execute(_KEYWORD_SEARCH, params)).all())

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

"""Compare keyword ranking functions, alone and fused with vector search, on SciFact.

This is the experiment behind the keyword ranker the service uses (see the README's
"Retrieval evaluation" section). It reuses a SciFact collection that `run_retrieval_eval.py`
ingested and kept, runs every test query through five keyword rankers, and scores each one
alone and fused with the service's vector results at three keyword weights.

Rankers (all match chunks containing any query term unless noted):
- `ts_rank_cd`: Postgres cover density ranking (the service's first version)
- `ts_rank_cd_all_terms`: same, but chunks must contain every term (websearch_to_tsquery AND)
- `ts_rank`: Postgres frequency ranking
- `ts_rank_len_norm`: `ts_rank` divided by 1 + log(document length)
- `idf`: sum of the BM25 inverse document frequency of matched terms (what the service uses)

Usage:
    uv run python evals/run_retrieval_eval.py --keep --modes vector
    uv run python evals/compare_keyword_rankers.py
"""

from __future__ import annotations

import asyncio
import re
import uuid
from pathlib import Path

from sqlalchemy import text

from rag_service.core.config import Settings
from rag_service.core.db import create_engine, create_sessionmaker
from rag_service.evaluation.metrics import dedupe, mrr_at_k, ndcg_at_k, recall_at_k
from rag_service.retrieval.embedders import build_embedder
from rag_service.retrieval.fusion import reciprocal_rank_fusion
from rag_service.retrieval.search import SearchService, VectorSearchTuning
from run_retrieval_eval import download, load_dataset

EVALS_DIR = Path(__file__).resolve().parent
DEPTH = 50
RRF_K = 60
KEYWORD_WEIGHTS = (1.0, 0.5, 0.3)

_ANY_TERM = (
    "SELECT id, document_id FROM chunks, websearch_to_tsquery('english', :any_terms) q "
    "WHERE collection_id = :cid AND tsv @@ q ORDER BY {rank} DESC, id LIMIT :depth"
)

RANKERS: dict[str, str] = {
    "ts_rank_cd": _ANY_TERM.format(rank="ts_rank_cd(tsv, q)"),
    "ts_rank_cd_all_terms": (
        "SELECT id, document_id FROM chunks, websearch_to_tsquery('english', :question) q "
        "WHERE collection_id = :cid AND tsv @@ q ORDER BY ts_rank_cd(tsv, q) DESC, id "
        "LIMIT :depth"
    ),
    "ts_rank": _ANY_TERM.format(rank="ts_rank(tsv, q)"),
    "ts_rank_len_norm": _ANY_TERM.format(rank="ts_rank(tsv, q, 1)"),
    "idf": """
        WITH terms AS (
            SELECT DISTINCT quote_literal(lexeme)::tsquery AS term
            FROM unnest(tsvector_to_array(to_tsvector('english', :question))) AS lexeme
        ),
        corpus AS (SELECT count(*)::float8 AS n FROM chunks WHERE collection_id = :cid),
        weighted AS (
            SELECT t.term, ln((corpus.n - df.n + 0.5) / (df.n + 0.5) + 1) AS idf
            FROM terms t CROSS JOIN corpus
            CROSS JOIN LATERAL (
                SELECT count(*)::float8 AS n FROM chunks c
                WHERE c.collection_id = :cid AND c.tsv @@ t.term
            ) df
        )
        SELECT c.id, c.document_id
        FROM chunks c JOIN weighted w ON c.tsv @@ w.term
        WHERE c.collection_id = :cid
        GROUP BY c.id, c.document_id
        ORDER BY sum(w.idf) DESC, c.id
        LIMIT :depth
    """,
}

Scores = tuple[float, float, float, float]


def any_terms(question: str) -> str:
    """OR the question's words together for websearch_to_tsquery."""
    words = dict.fromkeys(word.lower() for word in re.findall(r"\w+", question))
    words.pop("or", None)
    return " or ".join(words)


def weighted_rrf(
    vector_ids: list[uuid.UUID], keyword_ids: list[uuid.UUID], keyword_weight: float
) -> list[uuid.UUID]:
    """Reciprocal rank fusion with a weight on the keyword list (1.0 is plain RRF)."""
    if keyword_weight == 1.0:
        return [item.key for item in reciprocal_rank_fusion([vector_ids, keyword_ids], k=RRF_K)]
    scores: dict[uuid.UUID, float] = {}
    best: dict[uuid.UUID, int] = {}
    for ranking, weight in ((vector_ids, 1.0), (keyword_ids, keyword_weight)):
        for rank, key in enumerate(ranking, start=1):
            scores[key] = scores.get(key, 0.0) + weight / (RRF_K + rank)
            best[key] = min(best.get(key, rank), rank)
    return sorted(scores, key=lambda key: (-scores[key], best[key]))


def score(ranked_docs: list[str], grades: dict[str, int]) -> Scores:
    return (
        recall_at_k(ranked_docs, grades, 5),
        recall_at_k(ranked_docs, grades, 10),
        mrr_at_k(ranked_docs, grades, 10),
        ndcg_at_k(ranked_docs, grades, 10),
    )


async def main() -> None:
    settings = Settings()
    dataset = load_dataset(download(EVALS_DIR / ".cache"), "test")
    engine = create_engine(settings)
    sessionmaker = create_sessionmaker(engine)
    embedder = build_embedder(settings)
    tuning = VectorSearchTuning(settings.hnsw_ef_search)

    async with sessionmaker() as session:
        collection_id = await session.scalar(
            text(
                "SELECT id FROM collections WHERE name LIKE 'eval-scifact-%' "
                "ORDER BY created_at DESC LIMIT 1"
            )
        )
        if collection_id is None:
            raise SystemExit("No kept SciFact collection: run run_retrieval_eval.py --keep first")
        rows = await session.execute(
            text("SELECT id, filename FROM documents WHERE collection_id = :cid"),
            {"cid": collection_id},
        )
        corpus_id = {row.id: row.filename.removesuffix(".md") for row in rows}

    totals: dict[str, list[Scores]] = {}
    for query_id, question in dataset.queries.items():
        grades = dataset.qrels[query_id]
        async with sessionmaker() as session:
            search = SearchService(session, embedder, tuning, candidates=DEPTH, rrf_k=RRF_K)
            vector_rows = await search._vector(collection_id, question, limit=DEPTH)
            chunk_doc = {row.id: row.document_id for row in vector_rows}
            vector_ids = [row.id for row in vector_rows]

            def docs(
                chunk_ids: list[uuid.UUID], chunk_doc: dict[uuid.UUID, uuid.UUID] = chunk_doc
            ) -> list[str]:
                return dedupe([corpus_id[chunk_doc[chunk_id]] for chunk_id in chunk_ids])

            totals.setdefault("vector only", []).append(score(docs(vector_ids), grades))
            params = {
                "cid": collection_id,
                "question": question,
                "any_terms": any_terms(question),
                "depth": DEPTH,
            }
            for name, sql in RANKERS.items():
                keyword_rows = (await session.execute(text(sql), params)).all()
                chunk_doc.update({row.id: row.document_id for row in keyword_rows})
                keyword_ids = [row.id for row in keyword_rows]
                totals.setdefault(f"{name}", []).append(score(docs(keyword_ids), grades))
                for weight in KEYWORD_WEIGHTS:
                    fused = weighted_rrf(vector_ids, keyword_ids, weight)
                    totals.setdefault(f"hybrid {name} w={weight}", []).append(
                        score(docs(fused), grades)
                    )
    await engine.dispose()

    print(f"| {'variant':<34} | R@5    | R@10   | MRR@10 | nDCG@10 |")
    print(f"|{'-' * 36}|--------|--------|--------|---------|")
    for name, rows_ in totals.items():
        means = [sum(column) / len(column) for column in zip(*rows_, strict=True)]
        print(f"| {name:<34} | " + " | ".join(f"{mean:.4f}" for mean in means) + "  |")


if __name__ == "__main__":
    asyncio.run(main())

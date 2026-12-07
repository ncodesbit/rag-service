"""Ranking metrics for retrieval evaluation.

All functions take a ranked list of document IDs (best first, duplicates already removed)
and the judged-relevant IDs for the query. nDCG uses linear gain, matching trec_eval and
therefore the numbers BEIR reports; with binary judgements it equals the exponential form.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence


def recall_at_k(ranked: Sequence[str], relevant: Collection[str], k: int) -> float:
    if not relevant:
        return 0.0
    hits = sum(1 for doc_id in ranked[:k] if doc_id in relevant)
    return hits / len(relevant)


def mrr_at_k(ranked: Sequence[str], relevant: Collection[str], k: int) -> float:
    for position, doc_id in enumerate(ranked[:k], start=1):
        if doc_id in relevant:
            return 1.0 / position
    return 0.0


def ndcg_at_k(ranked: Sequence[str], relevance: Mapping[str, int], k: int) -> float:
    """nDCG@k with graded relevance (`relevance` maps doc ID to grade; absent means 0)."""
    dcg = sum(
        relevance.get(doc_id, 0) / math.log2(position + 1)
        for position, doc_id in enumerate(ranked[:k], start=1)
    )
    ideal = sorted((grade for grade in relevance.values() if grade > 0), reverse=True)[:k]
    idcg = sum(grade / math.log2(position + 1) for position, grade in enumerate(ideal, start=1))
    return dcg / idcg if idcg > 0 else 0.0


def dedupe(ids: Sequence[str]) -> list[str]:
    """Keep the first occurrence of each ID (several chunks can map to one document)."""
    seen: set[str] = set()
    ordered: list[str] = []
    for doc_id in ids:
        if doc_id not in seen:
            seen.add(doc_id)
            ordered.append(doc_id)
    return ordered

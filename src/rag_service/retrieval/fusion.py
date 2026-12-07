"""Reciprocal Rank Fusion (Cormack, Clarke & Buettcher, SIGIR 2009).

RRF merges ranked lists using ranks only: score(d) = sum over lists of 1 / (k + rank(d)).
It needs no score normalisation, which matters here because IDF-weighted keyword scores and
cosine similarity live on unrelated scales.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Hashable, Sequence

DEFAULT_RRF_K = 60


@dataclass(frozen=True, slots=True)
class FusedItem[K: Hashable]:
    key: K
    score: float
    ranks: tuple[int | None, ...]
    """1-based rank of the item in each input list (same order as the input), or None."""


def reciprocal_rank_fusion[K: Hashable](
    rankings: Sequence[Sequence[K]], *, k: int = DEFAULT_RRF_K
) -> list[FusedItem[K]]:
    """Fuse ranked lists of keys, best first.

    Duplicate keys within one list count once, at their best rank. Ties are broken by the
    best rank an item reached in any list, then by the order of first appearance, so the
    output is fully deterministic.
    """
    if k <= 0:
        raise ValueError("k must be positive")

    ranks: dict[K, list[int | None]] = {}
    for list_index, ranking in enumerate(rankings):
        for position, key in enumerate(ranking, start=1):
            item_ranks = ranks.setdefault(key, [None] * len(rankings))
            if item_ranks[list_index] is None:
                item_ranks[list_index] = position

    fused = [
        FusedItem(
            key=key,
            score=sum(1.0 / (k + rank) for rank in item_ranks if rank is not None),
            ranks=tuple(item_ranks),
        )
        for key, item_ranks in ranks.items()
    ]
    first_seen = {key: order for order, key in enumerate(ranks)}
    fused.sort(
        key=lambda item: (
            -item.score,
            min(rank for rank in item.ranks if rank is not None),
            first_seen[item.key],
        )
    )
    return fused

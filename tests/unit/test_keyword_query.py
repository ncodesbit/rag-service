from __future__ import annotations

import pytest

from rag_service.retrieval.search import keyword_query


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("redis rate limiter", "redis or rate or limiter"),
        ("What backs the Rate-Limiter?", "what or backs or the or rate or limiter"),
        ("redis redis REDIS", "redis"),
        ("this or that", "this or that"),
        ('"quoted" -excluded', "quoted or excluded"),
        ("?!", ""),
    ],
)
def test_keyword_query_ors_the_words(query: str, expected: str) -> None:
    assert keyword_query(query) == expected

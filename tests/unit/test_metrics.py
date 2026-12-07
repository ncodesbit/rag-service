from __future__ import annotations

import math

import pytest

from rag_service.evaluation.metrics import dedupe, mrr_at_k, ndcg_at_k, recall_at_k


def test_recall_at_k() -> None:
    ranked = ["a", "b", "c", "d"]
    assert recall_at_k(ranked, {"b", "d"}, k=2) == 0.5
    assert recall_at_k(ranked, {"b", "d"}, k=4) == 1.0
    assert recall_at_k(ranked, {"z"}, k=4) == 0.0
    assert recall_at_k(ranked, set(), k=4) == 0.0


def test_mrr_at_k() -> None:
    assert mrr_at_k(["a", "b", "c"], {"b", "c"}, k=10) == 0.5
    assert mrr_at_k(["a", "b", "c"], {"c"}, k=2) == 0.0
    assert mrr_at_k(["a"], {"a"}, k=1) == 1.0


def test_ndcg_perfect_and_empty() -> None:
    assert ndcg_at_k(["a", "b"], {"a": 1, "b": 1}, k=10) == pytest.approx(1.0)
    assert ndcg_at_k(["x", "y"], {"a": 1}, k=10) == 0.0
    assert ndcg_at_k(["a"], {}, k=10) == 0.0


def test_ndcg_binary_example() -> None:
    # Relevant doc at rank 2 of 1 relevant: DCG = 1/log2(3), IDCG = 1.
    assert ndcg_at_k(["x", "a"], {"a": 1}, k=10) == pytest.approx(1 / math.log2(3))


def test_ndcg_graded_uses_linear_gain() -> None:
    ranked = ["b", "a"]
    relevance = {"a": 2, "b": 1}
    dcg = 1 / math.log2(2) + 2 / math.log2(3)
    idcg = 2 / math.log2(2) + 1 / math.log2(3)
    assert ndcg_at_k(ranked, relevance, k=10) == pytest.approx(dcg / idcg)


def test_ndcg_cutoff_ignores_lower_ranks() -> None:
    assert ndcg_at_k(["x", "y", "a"], {"a": 1}, k=2) == 0.0


def test_dedupe_keeps_first_occurrence() -> None:
    assert dedupe(["a", "b", "a", "c", "b"]) == ["a", "b", "c"]

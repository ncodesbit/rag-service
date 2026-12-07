from __future__ import annotations

import pytest

from rag_service.retrieval.fusion import reciprocal_rank_fusion


def test_items_in_both_lists_outrank_items_in_one() -> None:
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "d"]], k=60)
    assert [item.key for item in fused] == ["b", "a", "d", "c"]


def test_scores_and_ranks() -> None:
    fused = {item.key: item for item in reciprocal_rank_fusion([["a", "b"], ["b"]], k=60)}
    assert fused["b"].score == pytest.approx(1 / 62 + 1 / 61)
    assert fused["b"].ranks == (2, 1)
    assert fused["a"].score == pytest.approx(1 / 61)
    assert fused["a"].ranks == (1, None)


def test_k_trades_off_top_ranks_against_agreement() -> None:
    # "x" is 4th in both lists; "a" and "b" are each 1st in one list only.
    lists = [["a", "p", "q", "x"], ["b", "r", "s", "x"]]
    # Small k: a single first place (1/2) beats two fourth places (2/5).
    assert reciprocal_rank_fusion(lists, k=1)[0].key == "a"
    # k=60 flattens the curve, so agreement between the lists wins.
    assert reciprocal_rank_fusion(lists, k=60)[0].key == "x"


def test_ties_break_by_best_rank_then_first_appearance() -> None:
    fused = reciprocal_rank_fusion([["a", "b"], ["b", "a"]], k=60)
    assert [item.key for item in fused] == ["a", "b"]  # equal scores, equal best rank


def test_duplicates_within_a_list_count_once_at_best_rank() -> None:
    [item] = reciprocal_rank_fusion([["a", "a", "a"]], k=60)
    assert item.score == pytest.approx(1 / 61)
    assert item.ranks == (1,)


def test_empty_inputs() -> None:
    assert reciprocal_rank_fusion([]) == []
    assert reciprocal_rank_fusion([[], []]) == []


def test_k_must_be_positive() -> None:
    with pytest.raises(ValueError, match="positive"):
        reciprocal_rank_fusion([["a"]], k=0)

from __future__ import annotations

import random

import pytest

from rag_service.jobs.backoff import BackoffPolicy


@pytest.mark.parametrize(("attempt", "ceiling"), [(1, 2.0), (2, 4.0), (3, 8.0), (4, 16.0)])
def test_delay_grows_exponentially_with_equal_jitter(attempt: int, ceiling: float) -> None:
    policy = BackoffPolicy(base_seconds=2.0, max_seconds=300.0, rng=random.Random(7))
    for _ in range(200):
        delay = policy.delay(attempt)
        assert ceiling / 2 <= delay <= ceiling


def test_delay_is_capped() -> None:
    policy = BackoffPolicy(base_seconds=2.0, max_seconds=30.0, rng=random.Random(7))
    assert all(15.0 <= policy.delay(50) <= 30.0 for _ in range(100))
    assert 15.0 <= policy.delay(10_000) <= 30.0  # huge attempt numbers do not overflow


def test_jitter_spreads_retries() -> None:
    policy = BackoffPolicy(base_seconds=2.0, max_seconds=300.0, rng=random.Random(1))
    assert len({round(policy.delay(5), 6) for _ in range(20)}) > 15


def test_attempt_must_be_positive() -> None:
    with pytest.raises(ValueError, match="attempt"):
        BackoffPolicy().delay(0)

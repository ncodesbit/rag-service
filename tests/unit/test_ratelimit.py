from __future__ import annotations

import fakeredis

from rag_service.api.ratelimit import RateLimiter


class Clock:
    def __init__(self, now: float) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


async def test_allows_up_to_limit_then_rejects_until_window_ends() -> None:
    clock = Clock(60 * 1000 + 20.0)  # 20 s into a 60 s window
    limiter = RateLimiter(fakeredis.FakeAsyncRedis(), limit=3, window_seconds=60, clock=clock)

    decisions = [await limiter.hit("ip:1.2.3.4") for _ in range(4)]

    assert [d.allowed for d in decisions] == [True, True, True, False]
    assert [d.remaining for d in decisions] == [2, 1, 0, 0]
    assert decisions[-1].retry_after_seconds == 40

    clock.now += 40  # next window
    assert (await limiter.hit("ip:1.2.3.4")).allowed


async def test_identities_have_separate_budgets() -> None:
    limiter = RateLimiter(fakeredis.FakeAsyncRedis(), limit=1, clock=Clock(0.0))
    assert (await limiter.hit("key:a")).allowed
    assert (await limiter.hit("key:b")).allowed
    assert not (await limiter.hit("key:a")).allowed


async def test_counter_keys_expire() -> None:
    redis = fakeredis.FakeAsyncRedis()
    limiter = RateLimiter(redis, limit=5, window_seconds=60, clock=Clock(120.0))
    await limiter.hit("ip:x")
    [key] = await redis.keys("ratelimit:*")
    assert 0 < await redis.ttl(key) <= 120

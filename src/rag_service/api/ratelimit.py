"""Fixed-window rate limiting backed by Redis.

One counter per (identity, window): `INCR` + `EXPIRE` in a MULTI block, so concurrent API
replicas share the budget and keys clean themselves up. A fixed window can admit up to twice
the limit across a window boundary; that is an accepted trade-off for an O(1), one-round-trip
check.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from redis.asyncio import Redis


@dataclass(frozen=True, slots=True)
class RateLimitDecision:
    allowed: bool
    limit: int
    remaining: int
    retry_after_seconds: int


class RateLimiter:
    def __init__(
        self,
        redis: Redis,
        *,
        limit: int,
        window_seconds: int = 60,
        prefix: str = "ratelimit",
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._redis = redis
        self._limit = limit
        self._window = window_seconds
        self._prefix = prefix
        self._clock = clock

    async def hit(self, identity: str) -> RateLimitDecision:
        now = self._clock()
        window = int(now // self._window)
        key = f"{self._prefix}:{identity}:{window}"
        async with self._redis.pipeline(transaction=True) as pipe:
            pipe.incr(key)
            pipe.expire(key, self._window * 2)
            count, _ = await pipe.execute()
        window_end = (window + 1) * self._window
        return RateLimitDecision(
            allowed=count <= self._limit,
            limit=self._limit,
            remaining=max(0, self._limit - count),
            retry_after_seconds=max(1, math.ceil(window_end - now)),
        )

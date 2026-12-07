"""Retry delay policy: capped exponential backoff with jitter."""

from __future__ import annotations

import random
from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class BackoffPolicy:
    base_seconds: float = 2.0
    max_seconds: float = 300.0
    rng: random.Random = field(default_factory=random.Random, compare=False)

    def delay(self, attempt: int) -> float:
        """Seconds to wait before retrying after failed attempt number `attempt` (1-based).

        Uses "equal jitter": half of the capped exponential delay is fixed, the other half is
        random. Retries never fire immediately, yet workers that failed together (for example
        when a dependency blipped) spread out instead of retrying in lockstep.
        """
        if attempt < 1:
            raise ValueError("attempt must be >= 1")
        exponent = min(attempt - 1, 32)  # 2**32 * base is far past any sane cap
        ceiling = min(self.max_seconds, self.base_seconds * 2**exponent)
        half = ceiling / 2
        return float(half + self.rng.uniform(0, half))

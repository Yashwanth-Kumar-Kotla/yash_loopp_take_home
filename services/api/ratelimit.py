"""In-process token buckets (spec §10). One API instance → in-memory is correct and fast.
Scale-out path: the same interface backed by Redis (documented trade-off in the README)."""

import time
from collections.abc import Callable
from dataclasses import dataclass, field


@dataclass
class TokenBucket:
    rate_per_s: float
    burst: float
    clock: Callable[[], float] = time.monotonic
    _state: dict[str, tuple[float, float]] = field(default_factory=dict)

    @classmethod
    def per_minute(cls, n: float, burst: float | None = None) -> "TokenBucket":
        return cls(rate_per_s=n / 60.0, burst=burst if burst is not None else n)

    def take(self, key: str) -> float | None:
        """Consume one token. Returns None if allowed, else seconds until a token is available."""
        now = self.clock()
        tokens, last = self._state.get(key, (self.burst, now))
        tokens = min(self.burst, tokens + (now - last) * self.rate_per_s)
        if tokens >= 1.0:
            self._state[key] = (tokens - 1.0, now)
            return None
        self._state[key] = (tokens, now)
        return (1.0 - tokens) / self.rate_per_s


@dataclass
class Limits:
    chat_session: TokenBucket = field(default_factory=lambda: TokenBucket.per_minute(10))
    chat_ip: TokenBucket = field(default_factory=lambda: TokenBucket.per_minute(30))
    voice_session: TokenBucket = field(
        default_factory=lambda: TokenBucket.per_minute(0.3, burst=3)
    )  # 3 / 10 min

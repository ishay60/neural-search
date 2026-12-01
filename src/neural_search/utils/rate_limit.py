"""In-memory fixed-window rate limiter."""

import math
import time


class RateLimiter:
    """Allow ``limit`` requests per client in each ``window``-second slot.

    ponytail: per-process memory, so each uvicorn worker or replica keeps its own
    counts; move the counters to Redis (INCR + EXPIRE) when running more than one.
    A fixed window lets a client send up to 2x ``limit`` across a slot boundary.
    """

    def __init__(self, limit: int, window: int) -> None:
        self.limit = limit
        self.window = window
        self.reset()

    def reset(self) -> None:
        self._slot = -1
        self._counts: dict[str, int] = {}

    def hit(self, key: str, now: float | None = None) -> int | None:
        """Count one request for ``key``.

        Returns None when it is allowed, otherwise the seconds until the next slot.
        """
        now = time.monotonic() if now is None else now
        slot = int(now // self.window)
        if slot != self._slot:
            # A new slot starts every count at zero, which also keeps memory bounded.
            self._slot = slot
            self._counts = {}
        count = self._counts.get(key, 0) + 1
        self._counts[key] = count
        if count <= self.limit:
            return None
        return max(1, math.ceil((slot + 1) * self.window - now))

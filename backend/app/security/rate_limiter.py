"""Sliding-window rate limiter, in memory: limits apply to one process."""

import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable

_WINDOW_SECONDS = 60.0
_MAX_KEYS = 10_000


class RateLimiter:
    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._hits: dict[tuple[str, str], deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, scope: str, client: str, per_minute: int) -> bool:
        now = self._clock()
        with self._lock:
            if len(self._hits) > _MAX_KEYS:
                stale = [k for k, h in self._hits.items() if not h or h[-1] <= now - 60]
                for key in stale:
                    del self._hits[key]
            hits = self._hits[scope, client]
            while hits and hits[0] <= now - _WINDOW_SECONDS:
                hits.popleft()
            if len(hits) >= per_minute:
                return False
            hits.append(now)
            return True

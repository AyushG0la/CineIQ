"""Usage caps so a public deployment can't run up your Claude bill."""
from __future__ import annotations

import time
from collections import deque
from typing import Callable


class UsageLimiter:
    """Allows at most `limit` uses in any rolling `window_seconds`."""

    def __init__(self, limit: int, window_seconds: float = 86400.0, clock: Callable[[], float] = time.time) -> None:
        self.limit = limit
        self.window = window_seconds
        self._clock = clock
        self._events: deque[float] = deque()

    def _prune(self) -> None:
        cutoff = self._clock() - self.window
        while self._events and self._events[0] <= cutoff:
            self._events.popleft()

    def can(self) -> bool:
        self._prune()
        return len(self._events) < self.limit

    def record(self) -> None:
        self._prune()
        self._events.append(self._clock())

    @property
    def remaining(self) -> int:
        self._prune()
        return max(0, self.limit - len(self._events))

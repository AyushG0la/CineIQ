"""Small security helpers for the admin login."""
from __future__ import annotations

import hmac
import time
from typing import Callable


class LoginGuard:
    """Checks a password in constant time and locks out after repeated failures.

    After `max_failures` wrong attempts, every attempt (even a correct one) is refused until
    `lockout_seconds` have passed, which makes guessing impractical.
    """

    def __init__(
        self,
        max_failures: int = 5,
        lockout_seconds: float = 900.0,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.max_failures = max_failures
        self.lockout_seconds = lockout_seconds
        self._clock = clock
        self._failures = 0
        self._locked_until = 0.0

    def locked_for(self) -> int:
        """Whole seconds still locked out (0 = not locked)."""
        remaining = self._locked_until - self._clock()
        return int(remaining) + 1 if remaining > 0 else 0

    def check(self, supplied: str, expected: str) -> bool:
        if not expected or self.locked_for() > 0:
            return False
        ok = hmac.compare_digest(supplied.encode("utf-8"), expected.encode("utf-8"))
        if ok:
            self._failures = 0
            return True
        self._failures += 1
        if self._failures >= self.max_failures:
            self._locked_until = self._clock() + self.lockout_seconds
            self._failures = 0
        return False

    @property
    def attempts_left(self) -> int:
        return max(0, self.max_failures - self._failures)

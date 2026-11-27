"""The brakes on guessing passwords, API tokens and tickets.

- Failed sign-ins and wrong tokens count per client address and account name together, so one person's typos behind
  a shared address (NAT, Docker Desktop) lock out only that name from there; a coarse cap per address, ten times
  higher, still stops one address trying many names. A signed-in session is never held up by either.
- Only a few sign-ins from one address, and one per account name, are checked at a time: a burst of parallel
  guesses can't slip past the counts, which are taken once each password is checked.
- Password hashes run a few at a time with a short queue (HashGate); past it a sign-in is answered 503 at once, so
  hashing never fills the worker threads other requests need.
"""

from __future__ import annotations

import asyncio
import math
import threading
import time
import weakref
from collections import OrderedDict, deque

from starlette.concurrency import run_in_threadpool

# The name a wrong API token or ticket counts under.
CREDENTIAL = "#credential"
# The coarse cap per address: this many times OS_AUTH_FAILURE_LIMIT, whatever the names.
ADDRESS_FACTOR = 10
# Sign-ins checked at once: from one address, and for one account name.
IN_FLIGHT_PER_ADDRESS = 2
IN_FLIGHT_PER_NAME = 1


def name_key(name: str) -> str:
    return str(name or "").strip().casefold()[:200]


class FailureCounter:
    """Refuses a key for ``lockout_s`` after ``limit`` failures within ``window_s``."""

    def __init__(self, limit: int, window_s: float = 60.0, lockout_s: float = 60.0, max_tracked: int = 10_000):
        self.limit = limit
        self.window_s = window_s
        self.lockout_s = lockout_s
        self.max_tracked = max_tracked
        self._failures: OrderedDict[str, deque[float]] = OrderedDict()
        self._locked_until: dict[str, float] = {}
        self._lock = threading.Lock()

    def retry_after(self, key: str) -> int | None:
        with self._lock:
            until = self._locked_until.get(key)
            if until is None:
                return None
            remaining = until - time.monotonic()
            if remaining <= 0:
                del self._locked_until[key]
                return None
            return math.ceil(remaining)

    def record(self, key: str) -> bool:
        """Count a failure; True when it locks the key out."""
        now = time.monotonic()
        with self._lock:
            if key not in self._failures and len(self._failures) >= self.max_tracked:
                self._failures.popitem(last=False)
            failures = self._failures.setdefault(key, deque(maxlen=self.limit))
            self._failures.move_to_end(key)
            failures.append(now)
            while failures and now - failures[0] > self.window_s:
                failures.popleft()
            if len(failures) < self.limit:
                return False
            del self._failures[key]
            self._locked_until[key] = now + self.lockout_s
            for stale in [k for k, until in self._locked_until.items() if until <= now]:
                del self._locked_until[stale]
            return True

    def forget(self, key: str) -> None:
        with self._lock:
            self._failures.pop(key, None)

    def clear(self) -> None:
        with self._lock:
            self._failures.clear()
            self._locked_until.clear()


class SignInLimits:
    """Failures per address and name with a coarse cap per address, and the sign-ins checked at once."""

    def __init__(self) -> None:
        self._limit: int | None = None
        self._pair: FailureCounter | None = None
        self._address: FailureCounter | None = None
        self._in_flight: dict[str, int] = {}
        self._lock = threading.Lock()

    def _counters(self, limit: int) -> tuple[FailureCounter | None, FailureCounter | None]:
        with self._lock:
            if limit != self._limit:
                self._limit = limit
                self._pair = FailureCounter(limit) if limit > 0 else None
                self._address = FailureCounter(limit * ADDRESS_FACTOR) if limit > 0 else None
            return self._pair, self._address

    def retry_after(self, ip: str, name: str, limit: int) -> int | None:
        """Seconds until ``ip`` may try ``name`` again, or None."""
        pair, address = self._counters(limit)
        waits = [w for w in (pair.retry_after(f"{ip}|{name_key(name)}") if pair else None,
                             address.retry_after(ip) if address else None) if w is not None]
        return max(waits) if waits else None

    def record_failure(self, ip: str, name: str, limit: int) -> bool:
        """Count a failure; True when it locks the address out, for this name or for all."""
        pair, address = self._counters(limit)
        locked = bool(pair and pair.record(f"{ip}|{name_key(name)}"))
        return bool(address and address.record(ip)) or locked

    def record_success(self, ip: str, name: str, limit: int) -> None:
        pair, _ = self._counters(limit)
        if pair:
            pair.forget(f"{ip}|{name_key(name)}")

    def enter(self, ip: str, name: str) -> bool:
        """Start checking a sign-in; False when too many from this address, or for this name, are being checked."""
        keys = (f"a|{ip}", f"n|{name_key(name)}")
        with self._lock:
            if (self._in_flight.get(keys[0], 0) >= IN_FLIGHT_PER_ADDRESS
                    or self._in_flight.get(keys[1], 0) >= IN_FLIGHT_PER_NAME):
                return False
            for key in keys:
                self._in_flight[key] = self._in_flight.get(key, 0) + 1
            return True

    def leave(self, ip: str, name: str) -> None:
        with self._lock:
            for key in (f"a|{ip}", f"n|{name_key(name)}"):
                count = self._in_flight.get(key, 0) - 1
                if count > 0:
                    self._in_flight[key] = count
                else:
                    self._in_flight.pop(key, None)

    def clear(self) -> None:
        with self._lock:
            self._limit = self._pair = self._address = None
            self._in_flight.clear()


class HashBusy(Exception):
    """More password checks are waiting than the queue holds."""


class HashGate:
    """Runs a password hash in a worker thread, ``slots`` at a time, with at most ``queue`` more waiting for one."""

    def __init__(self, slots: int = 2, queue: int = 4) -> None:
        self.slots = slots
        self.queue = queue
        self.admitted = 0
        self._semaphores: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()

    async def run(self, fn, *args):
        if self.admitted >= self.slots + self.queue:
            raise HashBusy()
        loop = asyncio.get_running_loop()
        semaphore = self._semaphores.get(loop)
        if semaphore is None:
            semaphore = self._semaphores[loop] = asyncio.Semaphore(self.slots)
        self.admitted += 1
        try:
            async with semaphore:
                return await run_in_threadpool(fn, *args)
        finally:
            self.admitted -= 1


sign_in_limits = SignInLimits()
hash_gate = HashGate()

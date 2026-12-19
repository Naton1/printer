"""In-process async TTL caches for best-effort, refresh-after-TTL data.

Two shapes, both serve-stale-on-failure and never raise:

- :class:`TtlCache` — a single global value (e.g. a headline list) refreshed
  after a TTL. Concurrent cold-cache callers are serialized by a lock so only
  one fetch runs.
- :class:`TtlCacheMany` — a per-key value set fetched in a single batch (e.g.
  per-symbol technicals, per-series macro rows). Lock-free: a rare duplicate
  batch fetch is harmless, and avoiding a global lock keeps unrelated keys from
  serializing.

Both are best-effort: a fetch that raises (or, for :class:`TtlCache`, returns
``None``) leaves the prior value in place and serves it stale rather than
propagating the error. They return ``None`` / omit a key only when nothing was
ever cached. By design these are process-global and shared across sessions —
the data they hold (market/macro snapshots) is global, not per-session.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import UTC, datetime

import structlog

logger = structlog.get_logger(__name__)


class TtlCache[T]:
    """Single-value async TTL cache: lock-protected, serve-stale-on-failure."""

    def __init__(self, ttl_seconds: float, *, name: str = "ttl_cache") -> None:
        self._ttl = ttl_seconds
        self._name = name
        self._value: T | None = None
        self._at: datetime | None = None
        self._lock: asyncio.Lock | None = None

    def _fresh(self, now: datetime) -> bool:
        return self._at is not None and (now - self._at).total_seconds() < self._ttl

    def clear(self) -> None:
        """Drop the cached value (forced refresh / test reset)."""
        self._value = None
        self._at = None

    async def get(self, fetch: Callable[[], Awaitable[T | None]]) -> T | None:
        """Return the fresh cached value, else fetch and cache it.

        *fetch* returns the new value, or ``None`` to signal "nothing fresh —
        keep serving the prior value" (e.g. an empty result). On exception the
        prior value is served. Returns ``None`` only when nothing has ever been
        cached.
        """
        if self._fresh(datetime.now(UTC)):
            return self._value

        # Lazy lock init — asyncio.Lock() needs a running loop, absent at import.
        if self._lock is None:
            self._lock = asyncio.Lock()
        async with self._lock:
            # Double-check — another waiter may have refreshed while we waited.
            if self._fresh(datetime.now(UTC)):
                return self._value
            try:
                value = await fetch()
            except Exception:
                logger.warning("ttl_cache_refresh_failed", cache=self._name, exc_info=True)
                return self._value  # serve stale (may be None)
            if value is None:
                return self._value  # nothing fresh; keep the prior value
            self._value = value
            self._at = datetime.now(UTC)
            return value


class TtlCacheMany[T]:
    """Keyed async TTL cache with a single batched fetch for the stale keys.

    Lock-free by design (see module docstring): a duplicate concurrent batch
    fetch is harmless, and skipping a global lock keeps unrelated keys from
    serializing behind one another.
    """

    def __init__(self, ttl_seconds: float, *, name: str = "ttl_cache_many") -> None:
        self._ttl = ttl_seconds
        self._name = name
        self._entries: dict[str, tuple[datetime, T]] = {}

    def _fresh(self, entry: tuple[datetime, T], now: datetime) -> bool:
        return (now - entry[0]).total_seconds() < self._ttl

    def clear(self) -> None:
        """Drop all cached entries (forced refresh / test reset)."""
        self._entries.clear()

    async def get_many(
        self,
        keys: Sequence[str],
        batch_fetch: Callable[[list[str]], Awaitable[Mapping[str, T]]],
    ) -> dict[str, T]:
        """Return cached-or-fetched values for *keys*.

        Fresh keys come from cache; stale/missing keys are fetched together via
        *batch_fetch* (called once, with the deduped stale keys). A key the
        batch doesn't return keeps its prior value (served stale) if one exists,
        else is omitted. Never raises.
        """
        unique = list(dict.fromkeys(keys))
        if not unique:
            return {}

        now = datetime.now(UTC)
        result: dict[str, T] = {}
        stale: list[str] = []
        for key in unique:
            entry = self._entries.get(key)
            if entry is not None and self._fresh(entry, now):
                result[key] = entry[1]
            else:
                stale.append(key)

        if stale:
            try:
                fetched = await batch_fetch(stale)
            except Exception:
                logger.warning("ttl_cache_many_refresh_failed", cache=self._name, exc_info=True)
                fetched = {}
            at = datetime.now(UTC)
            for key in stale:
                value = fetched.get(key)
                if value is not None:
                    self._entries[key] = (at, value)
                    result[key] = value
                else:
                    prior = self._entries.get(key)
                    if prior is not None:
                        result[key] = prior[1]  # serve stale on miss/failure
        return result

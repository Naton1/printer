"""Per-run web-fetch revalidation cache (``AgentRunContext.fetch_cache``).

Only pages served with an HTTP validator (ETag / Last-Modified) are stored,
and every repeat fetch still hits the origin with a conditional request — the
origin arbitrates freshness via 304 Not Modified. Pages without validators
(live feeds, rendered pages) are never cached, so agents polling a URL for
updates always see the origin's answer.
"""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

import structlog

if TYPE_CHECKING:
    from printer.mcp.tools.research.web_fetch import FetchResult

logger = structlog.get_logger()

# Bounds what one run can pin in memory. Entries are extracted markdown, so
# even a large PDF manual stays a small fraction of this; the eviction mostly
# protects long-lived watcher windows rather than single cycles.
_MAX_TOTAL_CHARS = 8_000_000


@dataclass(slots=True)
class CachedPage:
    """A validator-bearing fetch result, reusable after a 304 revalidation.

    ``summaries`` maps query → summary body; entries are read and written only
    against the exact content they were computed from.
    """

    result: FetchResult
    summaries: dict[str, str] = field(default_factory=dict)

    @property
    def chars(self) -> int:
        return len(self.result.content) + sum(len(q) + len(s) for q, s in self.summaries.items())


class FetchCache:
    """Per-run store backing conditional revalidation of ``fetch_webpage``.

    The instance rides onto delegate contexts (subagents) via
    ``dataclasses.replace``, so one run tree shares it; it dies with the run.
    """

    def __init__(self, max_chars: int = _MAX_TOTAL_CHARS) -> None:
        self._pages: OrderedDict[str, CachedPage] = OrderedDict()
        self._max_chars = max_chars
        self._inflight: dict[str, asyncio.Future[Any]] = {}

    async def single_flight[T](self, key: str, factory: Callable[[], Awaitable[T]]) -> T:
        """Run *factory*, coalescing concurrent callers of one *key*: the
        first caller runs it and the rest await its result (or its error).

        A waiter's cancellation reaches only that waiter; when the running
        caller itself is torn down, one waiter takes over and runs *factory*.
        """
        while (flight := self._inflight.get(key)) is not None:
            logger.info("web_fetch_coalesced", url=key)
            try:
                # Shielded: cancelling a task cancels the future it awaits,
                # and this future is shared.
                return cast(T, await asyncio.shield(flight))
            except asyncio.CancelledError:
                if flight.cancelled():
                    continue  # the leader's run was torn down, not ours — take over
                raise
        fut: asyncio.Future[T] = asyncio.get_running_loop().create_future()
        self._inflight[key] = fut
        try:
            value = await factory()
            fut.set_result(value)
            return value
        except Exception as e:
            fut.set_exception(e)
            fut.exception()  # waiters are optional — mark retrieved
            raise
        finally:
            if not fut.done():
                fut.cancel()
            del self._inflight[key]

    def page(self, url: str) -> CachedPage | None:
        """Return the cached page for *url*, refreshing its eviction recency."""
        page = self._pages.get(url)
        if page is not None:
            self._pages.move_to_end(url)
        return page

    def store(self, url: str, page: CachedPage) -> None:
        """Store *page*, evicting oldest entries to stay in budget.

        Replacing an entry with identical content keeps its accumulated
        summaries (concurrent callers of one flight all store the same page)
        and just refreshes the validators.
        """
        existing = self._pages.get(url)
        if existing is not None and existing.result.content == page.result.content:
            existing.result = page.result
            self._pages.move_to_end(url)
            return
        if page.chars > self._max_chars:
            return
        self._pages[url] = page
        self._pages.move_to_end(url)
        self._evict_over_budget()

    def summary(self, url: str, query: str, *, content: str) -> str | None:
        """The stored summary for (*url*, *query*), or None.

        Served only when *content* matches the cached page, so a summary is
        never reused against content it wasn't computed from.
        """
        page = self._pages.get(url)
        if page is None or page.result.content != content:
            return None
        return page.summaries.get(query)

    def store_summary(self, url: str, query: str, summary: str, *, content: str) -> None:
        """Record a query's summary for *url*.

        No-op unless *content* — what the summary was computed from — matches
        the cached page, so a summary of rendered or since-changed content can
        never be served against a 304 of the cached copy.
        """
        page = self._pages.get(url)
        if page is None or page.result.content != content:
            return
        page.summaries[query] = summary
        self._pages.move_to_end(url)
        self._evict_over_budget()

    def _evict_over_budget(self) -> None:
        total = sum(p.chars for p in self._pages.values())
        while total > self._max_chars:
            _, evicted = self._pages.popitem(last=False)
            total -= evicted.chars

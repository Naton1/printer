"""Shared per-feed poll streams owned by ``FeedStreamManager``.

Both Truth Social and Alpaca news are polled by one shared background task per
account and consumers read from a bounded cache. For Truth Social this exists
because the public API is rate-limited per IP; for Alpaca news
it exists because Alpaca's WebSocket alternative caps at 1 connection per
account (paper and live keys share the slot), so per-session WS is infeasible
and the shared poller is the workable path. Latency is set upstream, per
source: fiscal.ai publishes in half-hourly batches, and a source that attaches
content after the headline (Benzinga did) is visible to this query only once
the content is attached.

Watcher feed-loops attach to a stream rather than making HTTP calls of their
own. Each consumer still owns its own cursor — the stream only shares the
underlying fetches. Lifecycle is refcounted via ``FeedStreamManager`` so
streams stop when no consumer is attached. The manager itself is
constructor-injected by ``StrategyManager`` — there is no module-level
singleton.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
from collections import Counter, deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

import structlog

from printer.brokers import market_data_for
from printer.support.alerts import NOOP_ALERTS, AlertEvent, AlertManager
from printer.support.backoff import exponential_backoff
from printer.support.task_registry import log_dead_task
from printer.support.text import truncate
from printer.support.types import MarketType
from printer.support.utils import error_text

if TYPE_CHECKING:
    from printer.config import Settings
    from printer.mcp.tools.research.truth_social import TruthSocialClient, TruthSocialPost
    from printer.support.ocr import OcrEngine
    from printer.trading.market_data import MarketDataProtocol
    from printer.trading.models import NewsArticle

logger = structlog.get_logger().bind(component="feed_streams")

# One poll per account every 60 s, a rate the per-IP limit has sustained
# without a 429; per-session 30 s polling spent most of its time in cooldown.
_TRUTH_SOCIAL_POLL_INTERVAL = 60.0

# Plenty of headroom: realDonaldTrump posts a few-dozen times/day at most,
# so a 50-post buffer covers consumers that have been asleep for days.
_TRUTH_SOCIAL_CACHE_LIMIT = 50

# The interval adds at most 5 s; the floor is upstream (see module docstring).
# Each poll re-fetches the trailing window, about 2 requests on average.
_ALPACA_NEWS_POLL_INTERVAL = 5.0

# Consumer back-window: the most arrivals a consumer blocked in an advisor call
# can fall behind before it loses items. Also the largest batch a consumer can
# hand the relevance gate, so the gate's vector cache must cover it.
_ALPACA_NEWS_CACHE_LIMIT = 1500

# Re-fetched every poll, because articles become visible out of timestamp
# order. 2.8x the longest timestamp-to-visible lag observed (650 s).
_ALPACA_NEWS_WINDOW = timedelta(minutes=30)

# 2.7x the most articles observed in one window (935).
_ALPACA_NEWS_FETCH_LIMIT = 2500

# Above the fetch limit, so every id in a fetch is remembered.
_ALPACA_NEWS_SEEN_LIMIT = 4 * _ALPACA_NEWS_FETCH_LIMIT

_STALE_HEADLINE_CHARS = 200

# 3.4x the longest gap between two articles of one source (7.0 h, a weekend).
_NEWS_SOURCE_QUIET_LIMIT = timedelta(hours=24)

# Maximum wait for the very first fetch when a new consumer attaches. Past
# this, ``get_posts_since`` returns empty so the feed loop can re-tick rather
# than block indefinitely on a wedged poller. The eager first fetch skips OCR
# (see ``_poll_loop``), so this only needs to cover the HTTP round-trip with
# margin for a slow cold ``get_account_id`` + statuses call.
_COLD_START_TIMEOUT_SECONDS = 20.0

# Periodic heartbeat for quiet polls (no new posts). One log per N polls so a
# silently-dead background task surfaces in dashboards within ~10 min.
_QUIET_POLL_HEARTBEAT_EVERY = 10

# On persistent fetch failure (e.g. the site refusing every request) the poll
# interval doubles per consecutive failure up to a cap, then resets on first
# success. Keeps a wedged feed from hammering the source and flooding logs every
# tick, while still self-healing the moment access returns.
_TRUTH_SOCIAL_BACKOFF_CAP = 1800.0  # 30 min
_ALPACA_NEWS_BACKOFF_CAP = 300.0  # 5 min


def _is_newer(post_id: str, cursor: str) -> bool:
    """Compare Mastodon snowflake IDs numerically; fall back to string order."""
    try:
        return int(post_id) > int(cursor)
    except ValueError:
        return post_id > cursor


class TruthSocialStream:
    """Shared background poller + cache for one Truth Social account.

    Multiple watcher feed-loops attach to the same stream; the background
    task fetches periodically while at least one consumer is attached.
    Consumers query :meth:`get_posts_since` with their own cursor — the
    cache is shared but cursors are per-consumer.

    Owned by :class:`FeedStreamManager`; not instantiated directly.
    """

    def __init__(self, acct: str, client: TruthSocialClient) -> None:
        self._acct = acct
        self._client = client
        self._cache: deque[TruthSocialPost] = deque(maxlen=_TRUTH_SOCIAL_CACHE_LIMIT)
        self._cache_lock = asyncio.Lock()
        self._first_fetch = asyncio.Event()
        self._refcount = 0
        self._task: asyncio.Task[None] | None = None
        self._poll_count = 0
        self._consecutive_failures = 0
        self._log = logger.bind(acct=acct)

    @property
    def refcount(self) -> int:
        return self._refcount

    async def attach(self) -> None:
        """Register a consumer; start (or restart) the background poll if not running.

        ``self._task.done()`` covers a task that exited unexpectedly so the
        next attach revives it instead of hanging consumers on cold-start.
        Logs the prior task's exception (if any) so the crash cause isn't
        swallowed by GC.

        The shared poll task runs in a fresh ``contextvars.Context()`` so it
        doesn't inherit the attaching consumer's session/cycle/role log bindings
        — those would otherwise misattribute every poll log to whichever session
        happened to start the stream, even after it detaches.
        """
        self._refcount += 1
        if self._task is None or self._task.done():
            if self._task is not None and self._task.done():
                log_dead_task(self._task, self._log, "truth_social_stream_task_died")
            self._first_fetch.clear()
            self._task = asyncio.create_task(
                self._poll_loop(),
                name=f"truth_social_stream:{self._acct}",
                context=contextvars.Context(),
            )

    async def detach(self) -> None:
        """Release a consumer; stop the background poll when the last consumer leaves."""
        self._refcount = max(0, self._refcount - 1)
        if self._refcount == 0:
            await self._stop_task()

    async def force_stop(self) -> None:
        """Cancel the poll task regardless of refcount — used by manager shutdown."""
        self._refcount = 0
        await self._stop_task()

    async def _stop_task(self) -> None:
        if self._task is None:
            return
        self._task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await self._task
        self._task = None
        self._first_fetch.clear()

    async def get_posts_since(self, since_id: str | None) -> list[TruthSocialPost]:
        """Return cached posts strictly newer than ``since_id`` (newest-first).

        With ``since_id=None`` returns the single newest cached post as a
        baseline candidate. Blocks briefly for the first cold-start fetch so
        a freshly-attached consumer doesn't race past the baseline; returns
        empty if the cold start times out.
        """
        try:
            await asyncio.wait_for(self._first_fetch.wait(), timeout=_COLD_START_TIMEOUT_SECONDS)
        except TimeoutError:
            self._log.warning("truth_social_stream_cold_start_timeout")
            return []
        async with self._cache_lock:
            if since_id is None:
                return list(self._cache)[:1]
            return [p for p in self._cache if _is_newer(p.id, since_id)]

    async def _poll_loop(self) -> None:
        # Eager first fetch so cold-start consumers unblock without waiting a
        # full interval. Skip OCR here: this fetch only seeds the baseline
        # cursor (the newest post's id), and OCR of a ~20-image burst can take
        # minutes — long enough to time out every cold start. Posts in this
        # batch are at-or-older-than the baseline and cursors only advance, so
        # they're never returned for gating; genuinely new posts come from the
        # steady-state fetches below, which transcribe normally.
        await self._fetch_once(transcribe=False)
        self._first_fetch.set()
        while True:
            try:
                await asyncio.sleep(self._poll_delay())
                await self._fetch_once()
            except asyncio.CancelledError:
                raise
            except Exception:
                # Any unexpected error: log and continue. ``_fetch_once`` already
                # swallows HTTP/network errors, so reaching here means a bug.
                self._log.error("truth_social_stream_loop_error", exc_info=True)

    def _poll_delay(self) -> float:
        return exponential_backoff(
            self._consecutive_failures,
            base_seconds=_TRUTH_SOCIAL_POLL_INTERVAL,
            max_seconds=_TRUTH_SOCIAL_BACKOFF_CAP,
        )

    async def _fetch_once(self, transcribe: bool = True) -> None:
        self._poll_count += 1
        async with self._cache_lock:
            cursor = self._cache[0].id if self._cache else None
        try:
            envelope = await self._client.get_posts(
                acct=self._acct, since_id=cursor, transcribe=transcribe
            )
        except Exception as e:
            self._consecutive_failures += 1
            self._log.warning(
                "truth_social_stream_fetch_failed",
                error=error_text(e),
                consecutive_failures=self._consecutive_failures,
                next_retry_seconds=self._poll_delay(),
            )
            return
        self._consecutive_failures = 0
        async with self._cache_lock:
            existing = {p.id for p in self._cache}
            new_count = 0
            for post in reversed(envelope.posts):
                if post.id in existing:
                    continue
                self._cache.appendleft(post)
                new_count += 1
        if new_count or self._poll_count % _QUIET_POLL_HEARTBEAT_EVERY == 1:
            # Log on new posts; otherwise once per heartbeat interval so a
            # silently-dead poll task is visible in logs within ~10 min.
            self._log.info(
                "truth_social_stream_polled",
                new_count=new_count,
                cache_size=len(self._cache),
                poll_count=self._poll_count,
            )


@dataclass(frozen=True, slots=True)
class _Arrival:
    seq: int
    arrived_at: datetime
    article: NewsArticle


@dataclass(frozen=True, slots=True)
class NewsBatch:
    """Articles read from the stream, newest first, and the cursor to resume from."""

    articles: list[NewsArticle]
    cursor: int


@dataclass(slots=True)
class _SourceState:
    last_article_at: datetime
    quiet_for: timedelta = timedelta(0)
    silent: bool = False


def _whole_hours(span: timedelta) -> int:
    return span // timedelta(hours=1)


class NewsSourceMonitor:
    """Tracks which sources the news feed is delivering, across stream restarts.

    Alerts once when a source has delivered nothing for
    ``_NEWS_SOURCE_QUIET_LIMIT`` of polling, once when no source has, and once
    when a source first appears after that much polling. A silent source that
    resumes is logged, not alerted.
    """

    def __init__(self, alerts: AlertManager) -> None:
        self._alerts = alerts
        self._sources: dict[str, _SourceState] = {}
        self._last_observed: datetime | None = None
        self._listened = timedelta(0)
        self._all_silent = False

    def observe(self, now: datetime, newest: dict[str, datetime]) -> None:
        """Record one successful fetch: *newest* maps each source that
        delivered an article to its newest ``created_at``."""
        # A fetch shows only its own window, so time the stream was stopped
        # or failing is not counted as silence.
        elapsed = timedelta(0)
        if self._last_observed is not None:
            elapsed = min(max(now - self._last_observed, timedelta(0)), _ALPACA_NEWS_WINDOW)
        self._last_observed = now
        self._listened += elapsed

        silent_lines: list[str] = []
        for source, state in self._sources.items():
            created_at = newest.get(source)
            if created_at is not None:
                state.quiet_for = timedelta(0)
                state.last_article_at = max(state.last_article_at, created_at)
                if state.silent:
                    state.silent = False
                    logger.info("alpaca_news_source_resumed", source=source)
                continue
            state.quiet_for += elapsed
            if state.silent or state.quiet_for < _NEWS_SOURCE_QUIET_LIMIT:
                continue
            state.silent = True
            quiet_hours = _whole_hours(state.quiet_for)
            last_article_at = state.last_article_at.isoformat()
            logger.warning(
                "alpaca_news_source_silent",
                source=source,
                last_article_at=last_article_at,
                quiet_hours=quiet_hours,
            )
            silent_lines.append(
                f"{source}: no article in {quiet_hours}h of polling (last {last_article_at})."
            )

        listened_hours = _whole_hours(self._listened)
        appeared = sorted(newest.keys() - self._sources.keys())
        appeared_lines: list[str] = []
        for source in appeared:
            self._sources[source] = _SourceState(last_article_at=newest[source])
            logger.info(
                "alpaca_news_source_first_seen", source=source, listened_hours=listened_hours
            )
            if self._listened >= _NEWS_SOURCE_QUIET_LIMIT:
                appeared_lines.append(
                    f"{source}: first article after {listened_hours}h of polling."
                )

        if newest:
            self._all_silent = False
        elif not self._all_silent:
            # With no source known yet, catches an empty feed after a restart.
            all_quiet_for = min(
                (state.quiet_for for state in self._sources.values()), default=self._listened
            )
            if all_quiet_for >= _NEWS_SOURCE_QUIET_LIMIT:
                self._all_silent = True
                quiet_hours = _whole_hours(all_quiet_for)
                logger.warning("alpaca_news_all_sources_silent", quiet_hours=quiet_hours)
                silent_lines.append(f"No source is delivering ({quiet_hours}h of polling).")

        if not silent_lines and not appeared_lines:
            return
        if silent_lines and appeared_lines:
            title = "News Sources Changed"
        elif silent_lines:
            title = "News Source Silent"
        else:
            title = "News Source Appeared"
        lines = silent_lines + appeared_lines
        others = sorted(
            f"{source} (last article {state.last_article_at.isoformat()})"
            for source, state in self._sources.items()
            if not state.silent and source not in appeared
        )
        if others:
            lines.append(f"Other sources: {', '.join(others)}.")
        lines.append("News triggers and news tools see only what the feed carries.")
        # Each transition alerts once, so the cooldown could only drop a
        # different transition inside the same hour.
        self._alerts.send_nowait(
            AlertEvent.NEWS_SOURCE_CHANGED,
            title,
            "\n".join(lines),
            severity="warning",
            skip_cooldown=True,
        )


class AlpacaNewsStream:
    """Shared background poller + cache for the Alpaca news firehose.

    One background task re-fetches the trailing window every
    ``_ALPACA_NEWS_POLL_INTERVAL`` seconds while a consumer is attached.
    Articles not seen before are numbered in arrival order and
    ``new_item_event`` is set. Consumers resolve their start time with
    :meth:`cursor_at` and read with :meth:`get_articles_after`; the cache is
    shared, cursors are per consumer. Symbol filtering happens client-side in
    the caller; the stream always pulls the unfiltered firehose.

    Owned by :class:`FeedStreamManager`; not instantiated directly.
    """

    def __init__(
        self,
        market_data: MarketDataProtocol,
        *,
        source_monitor: NewsSourceMonitor,
        now_fn: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._md = market_data
        self._source_monitor = source_monitor
        self._now_fn = now_fn
        # Oldest first; ``arrived_at`` never decreases along ``seq`` while the
        # clock doesn't step back.
        self._cache: deque[_Arrival] = deque(maxlen=_ALPACA_NEWS_CACHE_LIMIT)
        # Insertion-ordered, so the oldest id is the one to forget.
        self._seen: dict[int, None] = {}
        self._seq = 0
        self._seeded = False
        self._truncated = False
        self._new_item_event = asyncio.Event()
        self._refcount = 0
        self._task: asyncio.Task[None] | None = None
        self._poll_count = 0
        self._consecutive_failures = 0
        self._log = logger

    @property
    def refcount(self) -> int:
        return self._refcount

    @property
    def new_item_event(self) -> asyncio.Event:
        """Set whenever new articles enter the cache, and once when the first
        fetch completes; consumers can await it to wake within the poll
        interval rather than a fixed tick.

        Consumers are responsible for clearing it before re-arming the wait —
        broadcast semantics are safe because every consumer re-reads from its
        own cursor on wake, so a missed signal only costs one extra timeout
        tick of latency, never an item.
        """
        return self._new_item_event

    async def attach(self) -> None:
        """Register a consumer; start (or restart) the background poll if not running.

        ``self._task.done()`` covers a poll task killed by an unexpected
        exception: without the restart, attached consumers would see no new
        arrivals. Logs the prior task's exception (if any) so the crash cause
        isn't swallowed by GC.

        The shared poll task runs in a fresh ``contextvars.Context()`` so its
        logs don't inherit the attaching consumer's session/cycle/role bindings.
        """
        self._refcount += 1
        if self._task is None or self._task.done():
            if self._task is not None and self._task.done():
                log_dead_task(self._task, self._log, "alpaca_news_stream_task_died")
            self._task = asyncio.create_task(
                self._poll_loop(), name="alpaca_news_stream", context=contextvars.Context()
            )

    async def detach(self) -> None:
        """Release a consumer; stop the background poll when the last consumer leaves."""
        self._refcount = max(0, self._refcount - 1)
        if self._refcount == 0:
            await self._stop_task()

    async def force_stop(self) -> None:
        """Cancel the poll task regardless of refcount — used by manager shutdown."""
        self._refcount = 0
        await self._stop_task()

    async def _stop_task(self) -> None:
        if self._task is None:
            return
        self._task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await self._task
        self._task = None
        self._new_item_event.clear()

    def cursor_at(self, when: datetime) -> int | None:
        """Sequence number of the last article that arrived at or before ``when``.

        0 when nothing had arrived by then. None until a fetch has completed.
        """
        if not self._seeded:
            return None
        if not self._cache:
            return self._seq
        cursor = self._cache[0].seq - 1
        for arrival in self._cache:
            if arrival.arrived_at > when:
                break
            cursor = arrival.seq
        return cursor

    def get_articles_after(self, seq: int) -> NewsBatch:
        """Articles that arrived after ``seq``, newest first, and the cursor to resume from."""
        articles: list[NewsArticle] = []
        for arrival in reversed(self._cache):
            if arrival.seq <= seq:
                break
            articles.append(arrival.article)
        return NewsBatch(articles=articles, cursor=self._seq)

    async def _poll_loop(self) -> None:
        # Eager first fetch so consumers resolve their baseline without
        # waiting a full interval.
        await self._fetch_once()
        while True:
            try:
                await asyncio.sleep(self._poll_delay())
                await self._fetch_once()
            except asyncio.CancelledError:
                raise
            except Exception:
                # ``_fetch_once`` already swallows HTTP/network errors, so
                # reaching here means a bug.
                self._log.error("alpaca_news_stream_loop_error", exc_info=True)

    def _poll_delay(self) -> float:
        return exponential_backoff(
            self._consecutive_failures,
            base_seconds=_ALPACA_NEWS_POLL_INTERVAL,
            max_seconds=_ALPACA_NEWS_BACKOFF_CAP,
        )

    async def _fetch_once(self) -> None:
        self._poll_count += 1
        start = self._now_fn() - _ALPACA_NEWS_WINDOW
        try:
            # Items without content stay out: a bodied article is visible
            # headline-only first, and admitting that state would dedup the
            # full one.
            articles = await self._md.get_news(
                limit=_ALPACA_NEWS_FETCH_LIMIT, start=start, exclude_contentless=True
            )
        except Exception as e:
            self._consecutive_failures += 1
            self._log.warning(
                "alpaca_news_stream_fetch_failed",
                error=error_text(e),
                consecutive_failures=self._consecutive_failures,
                next_retry_seconds=self._poll_delay(),
            )
            return
        self._consecutive_failures = 0
        # Read after the fetch: a watcher that starts during a slow fetch then
        # sees its items as arriving after its start.
        now = self._now_fn()

        # Once per full window, not once per poll while it stays full.
        truncated = len(articles) >= _ALPACA_NEWS_FETCH_LIMIT
        if truncated and not self._truncated:
            self._log.warning("alpaca_news_window_truncated", limit=_ALPACA_NEWS_FETCH_LIMIT)
        self._truncated = truncated

        # The first fetch is baseline: when its items became visible is
        # unknown, and ``created_at`` is the earliest they could have.
        seeded = self._seeded
        newest_before = max((a.article.created_at for a in self._cache), default=None)
        late_count = stale_count = 0
        max_lag = 0.0
        newest: dict[str, datetime] = {}
        new_by_source: Counter[str] = Counter()
        unseen = {a.id: a for a in articles if a.id not in self._seen}
        for article in sorted(unseen.values(), key=lambda a: (a.created_at, a.id)):
            self._seen[article.id] = None
            if len(self._seen) > _ALPACA_NEWS_SEEN_LIMIT:
                del self._seen[next(iter(self._seen))]
            # ``start`` filters on ``updated_at``, so the fetch also returns
            # old articles that were re-updated, and new ones published with a
            # backdated timestamp. The two can't be told apart; neither is news.
            if article.created_at < start:
                stale_count += 1
                if seeded:
                    self._log.info(
                        "alpaca_news_stale_dropped",
                        id=article.id,
                        source=article.source,
                        created_at=article.created_at.isoformat(),
                        updated_at=article.updated_at.isoformat(),
                        headline=truncate(article.headline, _STALE_HEADLINE_CHARS),
                    )
                continue
            self._seq += 1
            arrived_at = now if seeded else min(article.created_at, now)
            self._cache.append(_Arrival(self._seq, arrived_at, article))
            newest[article.source] = article.created_at
            if seeded:
                new_by_source[article.source] += 1
                max_lag = max(max_lag, (now - article.created_at).total_seconds())
                if newest_before is not None and article.created_at < newest_before:
                    late_count += 1
        self._seeded = True
        new_count = new_by_source.total()

        if new_count or not seeded:
            self._new_item_event.set()
        if new_count or stale_count or self._poll_count % _QUIET_POLL_HEARTBEAT_EVERY == 1:
            self._log.info(
                "alpaca_news_stream_polled",
                new_count=new_count,
                late_count=late_count,
                max_lag_seconds=round(max_lag, 1),
                stale_count=stale_count,
                cache_size=len(self._cache),
                poll_count=self._poll_count,
                sources=dict(sorted(new_by_source.items())),
            )
        # Last, so a fault here cannot stop consumers being woken.
        self._source_monitor.observe(now, newest)


class FeedStreamManager:
    """Owns shared per-account feed-poll streams across all sessions.

    Constructor-injected by ``StrategyManager`` so streams have a clear
    process-level owner and tests can construct their own instance. Each
    consumer calls the relevant ``acquire_*`` on attach and ``release_*`` on
    detach; the underlying poll loop runs only while at least one consumer is
    attached.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        ocr: OcrEngine | None = None,
        alerts: AlertManager = NOOP_ALERTS,
    ) -> None:
        self._settings = settings
        self._ocr = ocr
        self._news_source_monitor = NewsSourceMonitor(alerts)
        self._truth_social_streams: dict[str, TruthSocialStream] = {}
        self._truth_social_client: TruthSocialClient | None = None
        self._alpaca_news_stream: AlpacaNewsStream | None = None
        # Manager-owned MD client so its lifetime spans across consumer
        # sleep-windows. A consumer's per-window stocks client gets closed at
        # the end of its window; if the stream borrowed it, every other
        # session's news watcher would silently lose its feed.
        self._alpaca_news_md: MarketDataProtocol | None = None
        self._lock = asyncio.Lock()

    def _ensure_truth_social_client(self) -> TruthSocialClient:
        """Lazily build the shared Truth Social client. Caller must hold ``self._lock``."""
        if self._truth_social_client is None:
            from printer.mcp.tools.research.truth_social import TruthSocialClient

            proxy = self._settings.truth_social_proxy if self._settings else None
            self._truth_social_client = TruthSocialClient(proxy=proxy, ocr=self._ocr)
        return self._truth_social_client

    async def get_truth_social_client(self) -> TruthSocialClient:
        """Return the shared Truth Social client, building it on first use.

        Lets callers resolve a handle (``get_account_id``) without acquiring a
        stream — acquiring would start a background poll loop on the account.
        """
        async with self._lock:
            return self._ensure_truth_social_client()

    async def acquire_truth_social(self, acct: str) -> TruthSocialStream:
        """Acquire (and start if needed) the shared stream for ``acct``."""
        normalized = acct.removeprefix("@")
        async with self._lock:
            client = self._ensure_truth_social_client()
            stream = self._truth_social_streams.get(normalized)
            if stream is None:
                stream = TruthSocialStream(normalized, client)
                self._truth_social_streams[normalized] = stream
            await stream.attach()
            return stream

    async def release_truth_social(self, acct: str) -> None:
        """Release one reference on the stream for ``acct``; reap when refcount hits 0."""
        normalized = acct.removeprefix("@")
        async with self._lock:
            stream = self._truth_social_streams.get(normalized)
            if stream is None:
                return
            await stream.detach()
            if stream.refcount == 0:
                del self._truth_social_streams[normalized]

    async def acquire_alpaca_news(self) -> AlpacaNewsStream | None:
        """Acquire (and start if needed) the shared Alpaca news stream.

        Builds the underlying market-data client lazily from the manager's
        Settings; subsequent acquires return the same singleton. Returns
        ``None`` when Settings weren't provided or when Alpaca creds are
        missing — caller should treat as "news fast-path unavailable".
        """
        async with self._lock:
            if self._alpaca_news_stream is None:
                if self._alpaca_news_md is None:
                    if self._settings is None:
                        return None
                    self._alpaca_news_md = market_data_for(self._settings, MarketType.STOCKS)
                    if self._alpaca_news_md is None:
                        return None
                self._alpaca_news_stream = AlpacaNewsStream(
                    self._alpaca_news_md, source_monitor=self._news_source_monitor
                )
            await self._alpaca_news_stream.attach()
            return self._alpaca_news_stream

    async def release_alpaca_news(self) -> None:
        """Release one reference on the Alpaca news stream; reap at refcount 0."""
        async with self._lock:
            if self._alpaca_news_stream is None:
                return
            await self._alpaca_news_stream.detach()
            if self._alpaca_news_stream.refcount == 0:
                self._alpaca_news_stream = None

    async def shutdown(self) -> None:
        """Cancel all active streams and close the underlying clients."""
        async with self._lock:
            for stream in list(self._truth_social_streams.values()):
                await stream.force_stop()
            self._truth_social_streams.clear()
            if self._truth_social_client is not None:
                with contextlib.suppress(Exception):
                    await self._truth_social_client.close()
                self._truth_social_client = None
            if self._alpaca_news_stream is not None:
                await self._alpaca_news_stream.force_stop()
                self._alpaca_news_stream = None
            if self._alpaca_news_md is not None:
                with contextlib.suppress(Exception):
                    await self._alpaca_news_md.close()
                self._alpaca_news_md = None

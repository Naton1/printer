"""Tests for shared per-feed poll streams.

The real ``TruthSocialClient`` / market-data clients do network IO — we
substitute an AsyncMock that returns canned envelopes (Truth Social) and a
fake with Alpaca's query semantics (news) so the stream's caching and
refcount logic is exercised in isolation.
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
from datetime import UTC, datetime, timedelta
from typing import cast
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import structlog

from printer.agents.sleep import feed_streams
from printer.agents.sleep.feed_streams import (
    AlpacaNewsStream,
    FeedStreamManager,
    TruthSocialStream,
)
from printer.mcp.tools.research.truth_social import (
    TruthSocialClient,
    TruthSocialPost,
    TruthSocialPosts,
)
from printer.support.alerts import NOOP_ALERTS, AlertEvent, AlertManager
from printer.trading.market_data import MarketDataProtocol
from printer.trading.models import NewsArticle
from tests.helpers import FakeNewsFeed, ManualClock, NewsFixture, make_news_article


def _post(post_id: str, content: str = "x") -> TruthSocialPost:
    return TruthSocialPost(
        id=post_id,
        created_at=datetime(2026, 5, 24, 5, 30, tzinfo=UTC),
        content_text=content,
        url=f"https://truthsocial.com/p/{post_id}",
        is_reblog=False,
        media_urls=[],
    )


def _envelope(*posts: TruthSocialPost) -> TruthSocialPosts:
    return TruthSocialPosts(
        acct="x",
        account_id="1",
        posts=list(posts),
        fetched_at=datetime.now(UTC),
    )


def _stub_client(*envelopes: TruthSocialPosts) -> AsyncMock:
    """Async client whose ``get_posts`` returns each envelope in sequence."""
    client = AsyncMock(spec=TruthSocialClient)
    if envelopes:
        client.get_posts.side_effect = list(envelopes)
    else:
        client.get_posts.return_value = _envelope()
    return client


def _manager_with_stub_client(client: AsyncMock) -> FeedStreamManager:
    """Build a manager wired to ``client`` instead of constructing a real one.

    The manager builds its own client lazily on first acquire; priming the
    slot lets tests inject a stub without monkey-patching the import path.
    """
    manager = FeedStreamManager()
    manager._truth_social_client = cast(TruthSocialClient, client)
    return manager


class TestTruthSocialStreamLifecycle:
    async def test_first_attach_starts_poll_task(self) -> None:
        client = _stub_client(_envelope(_post("100")))
        stream = TruthSocialStream("x", cast(TruthSocialClient, client))
        await stream.attach()
        # First fetch is awaited in the poll task — wait for it.
        await asyncio.wait_for(stream._first_fetch.wait(), timeout=2.0)
        assert stream.refcount == 1
        assert stream._task is not None
        await stream.detach()

    async def test_last_detach_stops_task(self) -> None:
        client = _stub_client(_envelope(_post("100")))
        stream = TruthSocialStream("x", cast(TruthSocialClient, client))
        await stream.attach()
        await asyncio.wait_for(stream._first_fetch.wait(), timeout=2.0)
        await stream.detach()
        assert stream.refcount == 0
        assert stream._task is None

    async def test_multiple_attaches_share_task(self) -> None:
        client = _stub_client(_envelope(_post("100")))
        stream = TruthSocialStream("x", cast(TruthSocialClient, client))
        await stream.attach()
        first_task = stream._task
        await stream.attach()
        await stream.attach()
        assert stream.refcount == 3
        assert stream._task is first_task  # not respawned
        await stream.detach()
        await stream.detach()
        assert stream.refcount == 1
        assert stream._task is first_task  # still alive
        await stream.detach()
        assert stream._task is None

    async def test_force_stop_zeroes_refcount(self) -> None:
        client = _stub_client(_envelope(_post("100")))
        stream = TruthSocialStream("x", cast(TruthSocialClient, client))
        await stream.attach()
        await stream.attach()
        await stream.force_stop()
        assert stream.refcount == 0
        assert stream._task is None


class TestTruthSocialStreamCache:
    async def test_cold_start_baseline_returns_newest(self) -> None:
        client = _stub_client(_envelope(_post("103"), _post("102"), _post("101")))
        stream = TruthSocialStream("x", cast(TruthSocialClient, client))
        await stream.attach()
        try:
            posts = await stream.get_posts_since(None)
        finally:
            await stream.detach()
        assert [p.id for p in posts] == ["103"]

    async def test_steady_state_returns_only_newer(self) -> None:
        client = _stub_client(_envelope(_post("105"), _post("104"), _post("103")))
        stream = TruthSocialStream("x", cast(TruthSocialClient, client))
        await stream.attach()
        try:
            posts = await stream.get_posts_since("103")
        finally:
            await stream.detach()
        assert [p.id for p in posts] == ["105", "104"]

    async def test_empty_timeline_returns_empty(self) -> None:
        client = _stub_client(_envelope())
        stream = TruthSocialStream("x", cast(TruthSocialClient, client))
        await stream.attach()
        try:
            posts = await stream.get_posts_since(None)
        finally:
            await stream.detach()
        assert posts == []

    async def test_eager_fetch_skips_transcription(self) -> None:
        # The cold-start fetch only seeds the baseline cursor, so it skips OCR
        # to avoid timing out on image-heavy bursts. Steady-state polls keep it.
        client = _stub_client(
            _envelope(_post("103"), _post("102")),
            _envelope(_post("104"), _post("103")),
        )
        stream = TruthSocialStream("x", cast(TruthSocialClient, client))
        await stream.attach()
        try:
            await asyncio.wait_for(stream._first_fetch.wait(), timeout=2.0)
            await stream._fetch_once()  # simulate a steady-state poll
        finally:
            await stream.detach()
        assert client.get_posts.call_args_list[0].kwargs["transcribe"] is False
        assert client.get_posts.call_args_list[1].kwargs["transcribe"] is True

    async def test_fetch_exception_does_not_block_first_fetch_event(self) -> None:
        # _fetch_once swallows transport errors so the first-fetch event still
        # fires; consumers see an empty cache rather than hanging.
        client = AsyncMock(spec=TruthSocialClient)
        client.get_posts.side_effect = RuntimeError("upstream down")
        stream = TruthSocialStream("x", cast(TruthSocialClient, client))
        await stream.attach()
        try:
            await asyncio.wait_for(stream._first_fetch.wait(), timeout=2.0)
            posts = await stream.get_posts_since(None)
            assert posts == []
        finally:
            await stream.detach()

    async def test_cold_start_timeout_returns_empty_when_task_wedged(self) -> None:
        # Client.get_posts hangs → first_fetch never sets → consumer hits timeout.
        client = AsyncMock(spec=TruthSocialClient)

        async def _hang(*_a: object, **_k: object) -> None:
            await asyncio.sleep(60)  # longer than COLD_START_TIMEOUT_SECONDS

        client.get_posts.side_effect = _hang
        stream = TruthSocialStream("x", cast(TruthSocialClient, client))
        # Patch the timeout to keep the test fast.
        import printer.agents.sleep.feed_streams as fs

        original = fs._COLD_START_TIMEOUT_SECONDS
        fs._COLD_START_TIMEOUT_SECONDS = 0.1
        try:
            await stream.attach()
            posts = await stream.get_posts_since(None)
            assert posts == []
        finally:
            fs._COLD_START_TIMEOUT_SECONDS = original
            await stream.force_stop()


class TestFeedStreamManager:
    async def test_acquire_creates_stream_first_time(self) -> None:
        manager = _manager_with_stub_client(_stub_client(_envelope(_post("100"))))
        try:
            stream = await manager.acquire_truth_social("x")
            assert stream.refcount == 1
        finally:
            await manager.shutdown()

    async def test_acquire_returns_same_stream_for_same_acct(self) -> None:
        manager = _manager_with_stub_client(_stub_client(_envelope(_post("100"))))
        try:
            s1 = await manager.acquire_truth_social("x")
            s2 = await manager.acquire_truth_social("x")
            assert s1 is s2
            assert s1.refcount == 2
        finally:
            await manager.shutdown()

    async def test_release_below_zero_no_error(self) -> None:
        manager = FeedStreamManager()
        # Releasing an acct that was never acquired must be safe —
        # TierOneClients.close() iterates over the cached dict, and a
        # double-close would call release twice.
        await manager.release_truth_social("never-attached")
        await manager.shutdown()

    async def test_release_reaps_when_refcount_hits_zero(self) -> None:
        manager = _manager_with_stub_client(_stub_client(_envelope(_post("100"))))
        try:
            await manager.acquire_truth_social("x")
            assert "x" in manager._truth_social_streams
            await manager.release_truth_social("x")
            assert "x" not in manager._truth_social_streams
        finally:
            await manager.shutdown()

    async def test_shutdown_force_stops_all_streams(self) -> None:
        manager = _manager_with_stub_client(_stub_client(_envelope(_post("100"))))
        s = await manager.acquire_truth_social("x")
        await manager.acquire_truth_social("x")  # refcount=2
        await manager.shutdown()
        # Even with refcount > 0, shutdown stops the task and clears state.
        assert s._task is None
        assert manager._truth_social_streams == {}

    async def test_acct_handle_strips_at_prefix(self) -> None:
        manager = _manager_with_stub_client(_stub_client(_envelope(_post("100"))))
        try:
            s1 = await manager.acquire_truth_social("@realDonaldTrump")
            s2 = await manager.acquire_truth_social("realDonaldTrump")
            assert s1 is s2
        finally:
            await manager.shutdown()


@pytest.mark.parametrize(
    ("post_id", "cursor", "expected"),
    [
        ("100", "99", True),
        ("100", "100", False),
        ("99", "100", False),
        # Mastodon-style 18-digit snowflake ids should compare numerically.
        ("116627825055821275", "116627825055821274", True),
        ("116627825055821274", "116627825055821275", False),
    ],
)
def test_is_newer_numeric(post_id: str, cursor: str, expected: bool) -> None:
    from printer.agents.sleep.feed_streams import _is_newer

    assert _is_newer(post_id, cursor) is expected


def test_is_newer_string_fallback_on_non_numeric() -> None:
    from printer.agents.sleep.feed_streams import _is_newer

    # Non-numeric ids fall through to string comparison.
    assert _is_newer("zebra", "apple") is True
    assert _is_newer("apple", "zebra") is False


# ── AlpacaNewsStream ──────────────────────────────────────────────────────


_BASE_TIME = datetime(2026, 5, 25, 18, 0, tzinfo=UTC)


def _at(seconds: float) -> datetime:
    return _BASE_TIME + timedelta(seconds=seconds)


def _article(
    article_id: int,
    *,
    offset_seconds: float = 0,
    updated_offset_seconds: float | None = None,
    symbols: list[str] | None = None,
    summary: str = "body",
    source: str = "benzinga",
) -> NewsArticle:
    created_at = _at(offset_seconds)
    return NewsArticle(
        id=article_id,
        headline=f"news {article_id}",
        source=source,
        url=f"https://example.com/{article_id}",
        summary=summary,
        created_at=created_at,
        updated_at=created_at if updated_offset_seconds is None else _at(updated_offset_seconds),
        symbols=symbols or [],
        author="",
        content=None,
    )


def _news() -> NewsFixture:
    """A stream that has not fetched yet, with its clock at ``_BASE_TIME``."""
    return NewsFixture(_BASE_TIME)


async def _seeded_news() -> NewsFixture:
    """A stream whose first fetch, at ``_BASE_TIME``, found nothing."""
    return await NewsFixture.seeded(_BASE_TIME)


def _ids_after(stream: AlpacaNewsStream, seq: int) -> list[int]:
    return [a.id for a in stream.get_articles_after(seq).articles]


def _logged(mock_log: MagicMock, event: str) -> list[dict[str, object]]:
    return [dict(call.kwargs) for call in mock_log.call_args_list if call.args[0] == event]


def _polled_fields(mock_info: MagicMock) -> dict[str, object]:
    """Fields of the last ``alpaca_news_stream_polled`` line."""
    return _logged(mock_info, "alpaca_news_stream_polled")[-1]


async def _first_fetch_done(stream: AlpacaNewsStream) -> None:
    await asyncio.wait_for(stream.new_item_event.wait(), timeout=2.0)


class TestAlpacaNewsStreamLifecycle:
    async def test_first_attach_starts_poll_task(self) -> None:
        stream = _news().stream
        await stream.attach()
        await _first_fetch_done(stream)
        assert stream.refcount == 1
        assert stream._task is not None
        await stream.detach()

    async def test_last_detach_stops_task(self) -> None:
        stream = _news().stream
        await stream.attach()
        await _first_fetch_done(stream)
        await stream.detach()
        assert stream.refcount == 0
        assert stream._task is None

    async def test_multiple_attaches_share_task(self) -> None:
        stream = _news().stream
        await stream.attach()
        first_task = stream._task
        await stream.attach()
        await stream.attach()
        assert stream.refcount == 3
        assert stream._task is first_task
        await stream.detach()
        await stream.detach()
        await stream.detach()
        assert stream._task is None

    async def test_force_stop_zeroes_refcount(self) -> None:
        stream = _news().stream
        await stream.attach()
        await stream.attach()
        await stream.force_stop()
        assert stream.refcount == 0
        assert stream._task is None

    async def test_attach_restarts_dead_task(self) -> None:
        """A poll task that exited unexpectedly leaves ``_task.done()`` true
        but not None; the next attach must start a new one.
        """
        stream = _news().stream

        async def _noop() -> None:
            return

        dead_task = asyncio.create_task(_noop())
        await dead_task
        stream._task = dead_task

        await stream.attach()
        assert stream._task is not dead_task
        assert stream._task is not None
        assert not stream._task.done()
        await stream.detach()

    async def test_revived_poll_task_keeps_arrival_state(self) -> None:
        news = _news()
        stream = news.stream
        news.feed.visible.append(_article(1, offset_seconds=-60))
        await stream.attach()
        await _first_fetch_done(stream)
        await news.fetch(_article(2, offset_seconds=3))
        cursor = stream.cursor_at(news.clock.now)
        assert cursor == 2

        task = stream._task
        assert task is not None
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        stream.new_item_event.clear()
        news.clock.advance(600)
        news.feed.visible.append(_article(3, offset_seconds=400))

        await stream.attach()
        assert stream._seeded
        await _first_fetch_done(stream)
        try:
            assert stream._task is not task
            assert stream._cache[-1].arrived_at == news.clock.now
            assert list(stream._seen) == [1, 2, 3]
            assert [a.seq for a in stream._cache] == [1, 2, 3]
            assert _ids_after(stream, cursor) == [3]
        finally:
            await stream.force_stop()

    async def test_attach_logs_dead_task_exception(self) -> None:
        """When attach() restarts a task that died with an exception, the
        exception should be logged on the restart path — otherwise GC emits
        a context-less ``Task exception was never retrieved`` warning.
        """
        stream = _news().stream

        async def _crashing() -> None:
            raise RuntimeError("eager fetch died")

        dead_task: asyncio.Task[None] = asyncio.create_task(_crashing())
        with contextlib.suppress(RuntimeError):
            await dead_task
        stream._task = dead_task

        with patch.object(stream._log, "error") as mock_error:
            await stream.attach()
        events = [call.args[0] for call in mock_error.call_args_list]
        assert "alpaca_news_stream_task_died" in events
        await stream.detach()


class TestAlpacaNewsStreamCache:
    async def test_every_fetch_requests_the_trailing_window(self) -> None:
        news = await _seeded_news()
        await news.fetch()

        assert news.feed.calls == [
            {
                "limit": feed_streams._ALPACA_NEWS_FETCH_LIMIT,
                "start": _at(seconds) - timedelta(minutes=30),
                "exclude_contentless": True,
            }
            for seconds in (0, 5)
        ]

    async def test_item_visible_after_a_newer_stamped_item_is_admitted(self) -> None:
        news = await _seeded_news()
        await news.fetch(_article(900, offset_seconds=3, source="fiscal.ai"))
        # Stamped four minutes before the item above, visible only now.
        await news.fetch(_article(100, offset_seconds=-240))

        assert _ids_after(news.stream, 0) == [100, 900]
        assert [(a.seq, a.article.id) for a in news.stream._cache] == [(1, 900), (2, 100)]

    async def test_same_second_lower_id_item_arriving_later_is_delivered(self) -> None:
        news = await _seeded_news()
        await news.fetch(_article(848, offset_seconds=2))
        cursor = news.stream.get_articles_after(0).cursor
        await news.fetch(_article(846, offset_seconds=2), advance=300)

        assert _ids_after(news.stream, cursor) == [846]

    async def test_overlapping_polls_admit_each_article_once(self) -> None:
        news = await _seeded_news()
        # 100 is returned twice by one fetch, as a page boundary can do.
        news.feed.visible += [
            _article(100, offset_seconds=1),
            _article(101, offset_seconds=2),
            _article(100, offset_seconds=1),
        ]
        for _ in range(5):
            await news.fetch()

        assert _ids_after(news.stream, 0) == [101, 100]
        assert news.stream.get_articles_after(0).cursor == 2

    async def test_headline_first_article_is_admitted_once_with_its_summary(self) -> None:
        news = await _seeded_news()
        news.feed.contentless.add(500)
        await news.fetch(_article(500, offset_seconds=1, summary=""), advance=30)
        assert _ids_after(news.stream, 0) == []

        # Same id and stamps; the content is attached later.
        news.feed.visible[-1] = _article(500, offset_seconds=1, summary="full summary")
        news.feed.contentless.discard(500)
        for _ in range(2):
            await news.fetch(advance=210)

        assert [a.summary for a in news.stream.get_articles_after(0).articles] == ["full summary"]

    async def test_article_with_stale_stamp_is_dropped_and_logged(self) -> None:
        news = _news()
        # Updated inside the window, created three hours before it.
        with patch.object(news.stream._log, "info") as mock_info:
            await news.fetch(
                _article(7, offset_seconds=-3 * 3600, updated_offset_seconds=-10), advance=0
            )
        assert "alpaca_news_stale_dropped" not in [c.args[0] for c in mock_info.call_args_list]
        assert _ids_after(news.stream, 0) == []

        with patch.object(news.stream._log, "info") as mock_info:
            await news.fetch(_article(9, offset_seconds=-3 * 3600, updated_offset_seconds=4))

        assert _ids_after(news.stream, 0) == []
        assert _polled_fields(mock_info)["stale_count"] == 1
        dropped = [
            c.kwargs for c in mock_info.call_args_list if c.args[0] == "alpaca_news_stale_dropped"
        ]
        assert dropped == [
            {
                "id": 9,
                "source": "benzinga",
                "created_at": _at(-3 * 3600).isoformat(),
                "updated_at": _at(4).isoformat(),
                "headline": "news 9",
            }
        ]

    async def test_first_fetch_is_baseline_except_items_stamped_after_spawn(self) -> None:
        spawn = _at(0)
        news = NewsFixture(_at(20))
        await news.fetch(
            _article(20, offset_seconds=-90), _article(21, offset_seconds=5), advance=0
        )

        cursor = news.stream.cursor_at(spawn)
        assert cursor == 1
        assert _ids_after(news.stream, cursor) == [21]

    async def test_first_fetch_arrival_is_never_after_the_fetch(self) -> None:
        news = _news()
        # 22 is stamped ahead of the clock.
        await news.fetch(
            _article(20, offset_seconds=-90), _article(22, offset_seconds=600), advance=0
        )

        assert [a.arrived_at for a in news.stream._cache] == [_at(-90), _at(0)]
        assert news.stream.cursor_at(_at(0)) == 2

    async def test_cursor_at_on_warm_stream_cuts_by_arrival_not_stamp(self) -> None:
        news = _news()
        await news.fetch(_article(1, offset_seconds=-60), advance=0)

        spawn = _at(10)
        # Stamped before the watcher started, visible after.
        await news.fetch(_article(2, offset_seconds=-30), advance=40)

        cursor = news.stream.cursor_at(spawn)
        assert cursor == 1
        assert _ids_after(news.stream, cursor) == [2]

    async def test_cursor_at_before_everything_cached_reads_the_whole_cache(self) -> None:
        news = await _seeded_news()
        assert news.stream.cursor_at(_at(-5)) == 0

        await news.fetch(_article(1, offset_seconds=1))
        assert news.stream.cursor_at(_at(-5)) == 0
        assert news.stream.cursor_at(_at(5)) == 1

    async def test_arrival_is_stamped_after_the_fetch_returns(self) -> None:
        news = await _seeded_news()

        def slow_fetch() -> None:
            news.feed.visible.append(_article(5, offset_seconds=2))
            news.clock.advance(4)

        news.feed.during_fetch = slow_fetch
        await news.fetch()

        watcher_start = _at(6)
        cursor = news.stream.cursor_at(watcher_start)
        assert cursor is not None
        assert _ids_after(news.stream, cursor) == [5]

    async def test_cursor_at_is_none_until_a_fetch_succeeds(self) -> None:
        news = _news()
        news.feed.error = RuntimeError("upstream down")
        await news.fetch(_article(1, offset_seconds=-60), advance=0)
        assert news.stream.cursor_at(_at(0)) is None

        news.feed.error = None
        await news.fetch(_article(2, offset_seconds=10), advance=30)

        # That fetch is the first: its items are baseline unless stamped after the start.
        cursor = news.stream.cursor_at(_at(0))
        assert cursor == 1
        assert _ids_after(news.stream, cursor) == [2]

    async def test_seeding_sets_new_item_event(self) -> None:
        news = _news()
        event = news.stream.new_item_event
        news.feed.error = RuntimeError("upstream down")
        await news.fetch(advance=0)
        assert not event.is_set()

        news.feed.error = None
        await news.fetch(advance=0)
        assert event.is_set()

        event.clear()
        await news.fetch()
        assert not event.is_set()

    async def test_new_item_event_set_on_new_articles(self) -> None:
        news = await _seeded_news()
        news.stream.new_item_event.clear()

        await news.fetch(_article(100, offset_seconds=1))
        assert news.stream.new_item_event.is_set()

    async def test_event_wakes_blocked_consumer(self) -> None:
        news = await _seeded_news()
        news.stream.new_item_event.clear()

        waiter = asyncio.create_task(news.stream.new_item_event.wait())
        await asyncio.sleep(0)  # let the waiter begin blocking
        assert not waiter.done()

        await news.fetch(_article(200, offset_seconds=1))
        await asyncio.wait_for(waiter, timeout=1.0)

    async def test_force_stop_clears_event_state(self) -> None:
        stream = _news().stream
        await stream.attach()
        await _first_fetch_done(stream)
        await stream.force_stop()
        assert not stream.new_item_event.is_set()

    async def test_seen_ids_are_bounded(self, monkeypatch: pytest.MonkeyPatch) -> None:
        assert feed_streams._ALPACA_NEWS_SEEN_LIMIT > feed_streams._ALPACA_NEWS_FETCH_LIMIT

        monkeypatch.setattr(feed_streams, "_ALPACA_NEWS_SEEN_LIMIT", 5)
        news = await _seeded_news()
        await news.fetch(*[_article(100 + i, offset_seconds=1) for i in range(8)])

        assert list(news.stream._seen) == [103, 104, 105, 106, 107]

    async def test_full_window_fetch_logs_truncation(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(feed_streams, "_ALPACA_NEWS_FETCH_LIMIT", 3)
        news = _news()
        log = news.stream._log
        with patch.object(log, "warning") as mock_warn:
            await news.fetch(
                _article(100, offset_seconds=-2), _article(101, offset_seconds=-1), advance=0
            )
        mock_warn.assert_not_called()

        with patch.object(log, "warning") as mock_warn:
            await news.fetch(_article(102, offset_seconds=1), _article(103, offset_seconds=2))
        mock_warn.assert_called_once_with("alpaca_news_window_truncated", limit=3)
        # Newest first, so the oldest part of the window is what went unread.
        assert _ids_after(news.stream, 2) == [103, 102]

        # Still full on the next poll: no second warning. An old article with a
        # fresh update sorts to the top, so truncation doesn't hide it.
        with (
            patch.object(log, "warning") as mock_warn,
            patch.object(log, "info") as mock_info,
        ):
            await news.fetch(_article(50, offset_seconds=-3 * 3600, updated_offset_seconds=9))
        mock_warn.assert_not_called()
        assert _polled_fields(mock_info)["stale_count"] == 1

        # The window empties and fills again: a new warning.
        await news.fetch(advance=3600)
        with patch.object(log, "warning") as mock_warn:
            await news.fetch(*[_article(200 + i, offset_seconds=3605 + i) for i in range(3)])
        mock_warn.assert_called_once_with("alpaca_news_window_truncated", limit=3)

    async def test_polled_log_reports_late_count_and_max_lag(self) -> None:
        news = _news()
        log = news.stream._log
        with patch.object(log, "info") as mock_info:
            await news.fetch(_article(1, offset_seconds=-60), advance=0)
        # The first fetch is baseline: nothing counts as new.
        assert _polled_fields(mock_info) == {
            "new_count": 0,
            "late_count": 0,
            "max_lag_seconds": 0.0,
            "stale_count": 0,
            "cache_size": 1,
            "poll_count": 1,
            "sources": {},
        }

        with patch.object(log, "info") as mock_info:
            await news.fetch(_article(900, offset_seconds=8, source="fiscal.ai"), advance=10)
        assert _polled_fields(mock_info)["late_count"] == 0

        # A slow fetch: lag is measured from the clock after it returns.
        news.feed.during_fetch = lambda: news.clock.advance(4)
        with patch.object(log, "info") as mock_info:
            await news.fetch(
                # Both stamped before 900; the reference stays at 900 for the whole poll.
                _article(100, offset_seconds=-246),
                _article(101, offset_seconds=5),
                # Same second as 900: recovered, not counted late.
                _article(899, offset_seconds=8),
                _article(901, offset_seconds=15),
                advance=6,
            )
        assert _polled_fields(mock_info) == {
            "new_count": 4,
            "late_count": 2,
            "max_lag_seconds": 266.0,
            "stale_count": 0,
            "cache_size": 6,
            "poll_count": 3,
            "sources": {"benzinga": 4},
        }

    async def test_polled_log_counts_new_articles_by_source(self) -> None:
        news = _news()
        log = news.stream._log
        with patch.object(log, "info") as mock_info:
            await news.fetch(_article(1, offset_seconds=-60), advance=0)
        assert _polled_fields(mock_info)["sources"] == {}

        with patch.object(log, "info") as mock_info:
            await news.fetch(
                _article(2, offset_seconds=1, source="fiscal.ai"),
                _article(3, offset_seconds=2),
                _article(4, offset_seconds=3),
            )
        fields = _polled_fields(mock_info)
        assert fields["sources"] == {"benzinga": 2, "fiscal.ai": 1}
        assert fields["new_count"] == 3

    async def test_consumers_cut_the_arrival_log_at_their_own_start(self) -> None:
        news = await _seeded_news()
        stream = news.stream
        for article_id in (1, 2, 3):
            await news.fetch(_article(article_id, offset_seconds=article_id * 10 - 5), advance=10)

        early = stream.cursor_at(_at(5))
        late = stream.cursor_at(_at(25))
        assert early is not None
        assert late is not None
        early_batch = stream.get_articles_after(early)
        late_batch = stream.get_articles_after(late)
        assert [a.id for a in early_batch.articles] == [3, 2, 1]
        assert [a.id for a in late_batch.articles] == [3]
        assert stream.get_articles_after(early_batch.cursor).articles == []
        assert stream.get_articles_after(late_batch.cursor).articles == []


# 24 h at the 20-minute spacing ``_poll`` defaults to.
_DAY_OF_POLLS = 72

_fresh_ids = itertools.count(1_000_000)

_ALERT_CLOSING = "News triggers and news tools see only what the feed carries."


def _fresh(clock: ManualClock, source: str) -> NewsArticle:
    """An article from *source* stamped at the clock's current time."""
    offset = (clock.now - _BASE_TIME).total_seconds()
    return _article(next(_fresh_ids), offset_seconds=offset, source=source)


async def _poll(news: NewsFixture, polls: int, *sources: str, minutes: float = 20) -> None:
    """Run *polls* polls *minutes* apart, each delivering one new article per source."""
    for _ in range(polls):
        news.clock.advance(minutes * 60)
        await news.fetch(*[_fresh(news.clock, source) for source in sources], advance=0)


async def _seeded_with(*sources: str) -> NewsFixture:
    """A stream whose first fetch delivered one article from each source."""
    news = _news()
    await _poll(news, 1, *sources, minutes=0)
    return news


def _alerts(alerts: MagicMock) -> list[tuple[str, list[str]]]:
    """Title and body lines of each source alert sent, oldest first."""
    calls = alerts.send_nowait.call_args_list
    for call in calls:
        assert call.args[0] is AlertEvent.NEWS_SOURCE_CHANGED
        assert call.kwargs == {"severity": "warning", "skip_cooldown": True}
    return [(call.args[1], call.args[2].splitlines()) for call in calls]


class TestNewsSourceMonitor:
    async def test_source_quiet_for_a_day_of_polling_alerts_once(self) -> None:
        news = await _seeded_with("benzinga", "fiscal.ai")
        with patch.object(news.stream._log, "warning") as mock_warn:
            await _poll(news, _DAY_OF_POLLS, "fiscal.ai")

        assert _alerts(news.alerts) == [
            (
                "News Source Silent",
                [
                    f"benzinga: no article in 24h of polling (last {_BASE_TIME.isoformat()}).",
                    f"Other sources: fiscal.ai (last article {_at(24 * 3600).isoformat()}).",
                    _ALERT_CLOSING,
                ],
            )
        ]
        assert _logged(mock_warn, "alpaca_news_source_silent") == [
            {"source": "benzinga", "last_article_at": _BASE_TIME.isoformat(), "quiet_hours": 24}
        ]

        await _poll(news, _DAY_OF_POLLS, "fiscal.ai")
        assert news.alerts.send_nowait.call_count == 1

    async def test_source_quiet_for_less_than_the_limit_does_not_alert(self) -> None:
        news = await _seeded_with("benzinga", "fiscal.ai")
        await _poll(news, _DAY_OF_POLLS - 1, "fiscal.ai")
        news.alerts.send_nowait.assert_not_called()

    async def test_time_the_stream_was_not_polling_is_not_quiet_time(self) -> None:
        news = await _seeded_with("benzinga", "fiscal.ai")
        await _poll(news, 1, "fiscal.ai", minutes=48 * 60)
        news.alerts.send_nowait.assert_not_called()

    async def test_failed_fetches_are_not_quiet_time(self) -> None:
        news = await _seeded_with("benzinga", "fiscal.ai")
        news.feed.error = RuntimeError("503")
        await _poll(news, 80)
        news.feed.error = None
        await _poll(news, 1, "fiscal.ai")
        news.alerts.send_nowait.assert_not_called()

    async def test_seed_fetch_marks_its_sources_as_delivering(self) -> None:
        news = await _seeded_with("benzinga")
        await _poll(news, _DAY_OF_POLLS, "fiscal.ai")
        [(title, body)] = _alerts(news.alerts)
        assert title == "News Source Silent"
        assert body[0].startswith("benzinga: no article in 24h of polling")

    async def test_silent_source_that_returns_is_logged_and_can_go_silent_again(self) -> None:
        news = await _seeded_with("benzinga", "fiscal.ai")
        await _poll(news, _DAY_OF_POLLS, "fiscal.ai")
        assert news.alerts.send_nowait.call_count == 1

        with patch.object(news.stream._log, "info") as mock_info:
            await _poll(news, 2, "benzinga", "fiscal.ai")
        assert _logged(mock_info, "alpaca_news_source_resumed") == [{"source": "benzinga"}]
        assert news.alerts.send_nowait.call_count == 1

        await _poll(news, _DAY_OF_POLLS, "fiscal.ai")
        titles = [title for title, _ in _alerts(news.alerts)]
        assert titles == ["News Source Silent", "News Source Silent"]

    async def test_source_first_seen_after_a_day_of_polling_alerts(self) -> None:
        news = await _seeded_with("fiscal.ai")
        await _poll(news, _DAY_OF_POLLS - 1, "fiscal.ai")
        await _poll(news, 1, "benzinga", "fiscal.ai")
        assert _alerts(news.alerts) == [
            (
                "News Source Appeared",
                [
                    "benzinga: first article after 24h of polling.",
                    f"Other sources: fiscal.ai (last article {_at(24 * 3600).isoformat()}).",
                    _ALERT_CLOSING,
                ],
            )
        ]

    async def test_sources_first_seen_within_the_first_day_do_not_alert(self) -> None:
        news = _news()
        with patch.object(news.stream._log, "info") as mock_info:
            await _poll(news, 1, "fiscal.ai", minutes=0)
            await _poll(news, 18, "fiscal.ai")
            await _poll(news, 1, "benzinga", "fiscal.ai")

        assert _logged(mock_info, "alpaca_news_source_first_seen") == [
            {"source": "fiscal.ai", "listened_hours": 0},
            {"source": "benzinga", "listened_hours": 6},
        ]
        news.alerts.send_nowait.assert_not_called()

    async def test_empty_feed_alerts_without_any_known_source(self) -> None:
        news = await _seeded_news()
        await _poll(news, 287, minutes=5)
        news.alerts.send_nowait.assert_not_called()
        with patch.object(news.stream._log, "warning") as mock_warn:
            await _poll(news, 2, minutes=5)
        assert _logged(mock_warn, "alpaca_news_all_sources_silent") == [{"quiet_hours": 24}]
        assert _alerts(news.alerts) == [
            (
                "News Source Silent",
                [
                    "No source is delivering (24h of polling).",
                    _ALERT_CLOSING,
                ],
            )
        ]

        await _poll(news, 1, "fiscal.ai", minutes=5)
        assert _alerts(news.alerts)[1:] == [
            (
                "News Source Appeared",
                [
                    "fiscal.ai: first article after 24h of polling.",
                    _ALERT_CLOSING,
                ],
            )
        ]

    async def test_only_source_going_silent_reports_none_delivering(self) -> None:
        news = await _seeded_with("fiscal.ai")
        await _poll(news, _DAY_OF_POLLS)
        assert _alerts(news.alerts) == [
            (
                "News Source Silent",
                [
                    f"fiscal.ai: no article in 24h of polling (last {_BASE_TIME.isoformat()}).",
                    "No source is delivering (24h of polling).",
                    _ALERT_CLOSING,
                ],
            )
        ]

    async def test_two_transitions_within_an_hour_both_alert(self) -> None:
        news = await _seeded_with("benzinga", "fiscal.ai")
        await _poll(news, _DAY_OF_POLLS, "fiscal.ai")
        await _poll(news, 1, "fiscal.ai")
        await _poll(news, 1, "fiscal.ai", "globenewswire", minutes=10)

        titles = [title for title, _ in _alerts(news.alerts)]
        assert titles == ["News Source Silent", "News Source Appeared"]

    async def test_silence_and_appearance_in_one_poll_share_an_alert(self) -> None:
        news = await _seeded_with("benzinga", "fiscal.ai")
        await _poll(news, _DAY_OF_POLLS - 1, "fiscal.ai")
        await _poll(news, 1, "fiscal.ai", "globenewswire")

        [(title, body)] = _alerts(news.alerts)
        assert title == "News Sources Changed"
        assert body[1:3] == [
            "globenewswire: first article after 24h of polling.",
            f"Other sources: fiscal.ai (last article {_at(24 * 3600).isoformat()}).",
        ]


def _manager_with_news_md(
    feed: FakeNewsFeed, *, alerts: AlertManager = NOOP_ALERTS
) -> FeedStreamManager:
    """Build a manager primed with a fake MD client for Alpaca news.

    Mirrors :func:`_manager_with_stub_client` for Truth Social — lets tests
    inject a fake without monkey-patching ``market_data_for``.
    """
    manager = FeedStreamManager(alerts=alerts)
    manager._alpaca_news_md = cast(MarketDataProtocol, feed)
    return manager


class TestFeedStreamManagerAlpacaNews:
    async def test_acquire_creates_stream_first_time(self) -> None:
        manager = _manager_with_news_md(FakeNewsFeed())
        try:
            stream = await manager.acquire_alpaca_news()
            assert stream is not None
            assert stream.refcount == 1
        finally:
            await manager.shutdown()

    async def test_acquire_returns_same_singleton(self) -> None:
        manager = _manager_with_news_md(FakeNewsFeed())
        try:
            s1 = await manager.acquire_alpaca_news()
            s2 = await manager.acquire_alpaca_news()
            assert s1 is not None
            assert s1 is s2
            assert s1.refcount == 2
        finally:
            await manager.shutdown()

    async def test_release_below_zero_no_error(self) -> None:
        manager = FeedStreamManager()
        # Releasing before any acquire must be safe.
        await manager.release_alpaca_news()
        await manager.shutdown()

    async def test_release_reaps_when_refcount_hits_zero(self) -> None:
        manager = _manager_with_news_md(FakeNewsFeed())
        try:
            await manager.acquire_alpaca_news()
            assert manager._alpaca_news_stream is not None
            await manager.release_alpaca_news()
            assert manager._alpaca_news_stream is None
        finally:
            await manager.shutdown()

    async def test_shutdown_force_stops_stream(self) -> None:
        manager = _manager_with_news_md(FakeNewsFeed())
        s = await manager.acquire_alpaca_news()
        await manager.acquire_alpaca_news()  # refcount=2
        await manager.shutdown()
        # Even with refcount > 0, shutdown stops the task and clears state.
        assert s is not None
        assert s._task is None
        assert manager._alpaca_news_stream is None

    async def test_acquire_returns_none_without_settings(self) -> None:
        # No settings + no primed MD client → no stream available.
        manager = FeedStreamManager()
        stream = await manager.acquire_alpaca_news()
        assert stream is None
        await manager.shutdown()

    async def test_md_client_outlives_consumer_close(self) -> None:
        """Regression: the stream's MD client must be manager-owned, not
        borrowed from a consumer's per-window market_data dict. Previously
        ``acquire_alpaca_news(md)`` captured the first acquirer's client, and
        when that consumer's ``TierOneClients.close()`` ran (closing every
        per-window MD client), the stream's reference became unusable for any
        other still-attached consumer. The fix moves client ownership to the
        manager so consumer scopes can come and go without breaking the stream.
        """
        md = FakeNewsFeed()
        manager = _manager_with_news_md(md)

        # Two simulated consumers attach.
        s1 = await manager.acquire_alpaca_news()
        s2 = await manager.acquire_alpaca_news()
        assert s1 is not None
        assert s1 is s2

        # The stream's MD client is the manager-owned one — not a borrowed
        # reference to anything the consumer owns.
        assert s1._md is manager._alpaca_news_md

        await _first_fetch_done(s1)

        # Consumer 1's scope ends: it closes its OWN per-window MD clients
        # (a separate stocks client built by TierOneClients.get_quote_client).
        # That close must NOT touch the manager-owned client the stream uses.
        per_window_client = AsyncMock()
        await per_window_client.close()
        assert not md.closed

        # Drive another fetch to prove the stream is still usable after a
        # consumer-side close would have torn down a borrowed client.
        md.visible.append(make_news_article())
        await s1._fetch_once()
        assert len(s1.get_articles_after(0).articles) == 1

        await manager.release_alpaca_news()  # consumer 1 releases (refcount→1)
        await manager.release_alpaca_news()  # consumer 2 releases (refcount→0)
        await manager.shutdown()

    async def test_shutdown_closes_manager_owned_md(self) -> None:
        md = FakeNewsFeed()
        manager = _manager_with_news_md(md)
        await manager.acquire_alpaca_news()
        await manager.shutdown()
        assert md.closed

    async def test_source_monitor_outlives_a_reaped_stream(self) -> None:
        feed = FakeNewsFeed()
        alerts = MagicMock(spec=AlertManager)
        manager = _manager_with_news_md(feed, alerts=alerts)
        clock = ManualClock(_BASE_TIME)

        async def acquire() -> AlpacaNewsStream:
            stream = await manager.acquire_alpaca_news()
            assert stream is not None
            # Before the poll task first runs, so every fetch reads this clock.
            stream._now_fn = clock
            await _first_fetch_done(stream)
            return stream

        try:
            feed.visible += [_fresh(clock, "benzinga"), _fresh(clock, "fiscal.ai")]
            first = await acquire()
            await manager.release_alpaca_news()
            assert manager._alpaca_news_stream is None

            # Gone from the feed, so only the monitor still knows benzinga.
            feed.visible.clear()
            second = await acquire()
            assert second is not first
            for _ in range(_DAY_OF_POLLS):
                clock.advance(20 * 60)
                feed.visible.append(_fresh(clock, "fiscal.ai"))
                await second._fetch_once()
        finally:
            await manager.shutdown()

        [(title, body)] = _alerts(alerts)
        assert title == "News Source Silent"
        assert body[0].startswith("benzinga: no article in 24h of polling")


class TestBackoff:
    async def test_truth_social_failure_increments_then_resets(self) -> None:
        client = AsyncMock(spec=TruthSocialClient)
        client.get_posts.side_effect = [
            RuntimeError("blocked"),
            RuntimeError("blocked"),
            _envelope(_post("100")),
        ]
        stream = TruthSocialStream("x", cast(TruthSocialClient, client))
        await stream._fetch_once()
        assert stream._consecutive_failures == 1
        await stream._fetch_once()
        assert stream._consecutive_failures == 2
        # A successful fetch resets the counter so the loop returns to base cadence.
        await stream._fetch_once()
        assert stream._consecutive_failures == 0

    async def test_alpaca_failure_increments_then_resets(self) -> None:
        news = _news()
        stream = news.stream
        news.feed.error = RuntimeError("down")
        await news.fetch()
        assert stream._consecutive_failures == 1
        news.feed.error = None
        await news.fetch()
        assert stream._consecutive_failures == 0


class TestPollTaskContextIsolation:
    """The shared poll task must not inherit the attaching consumer's log
    context — otherwise every poll log is misattributed to whichever session
    happened to start the stream, even after it detaches.
    """

    async def test_truth_social_poll_task_runs_in_clean_context(self) -> None:
        seen: dict[str, object] = {}

        async def _capture(**_kwargs: object) -> TruthSocialPosts:
            seen.update(structlog.contextvars.get_contextvars())
            return _envelope(_post("100"))

        client = AsyncMock(spec=TruthSocialClient)
        client.get_posts.side_effect = _capture
        stream = TruthSocialStream("x", cast(TruthSocialClient, client))

        structlog.contextvars.bind_contextvars(
            session_id="leaked-session", cycle_id="leaked-cycle", role="watcher"
        )
        try:
            await stream.attach()
            await asyncio.wait_for(stream._first_fetch.wait(), timeout=2.0)
        finally:
            structlog.contextvars.clear_contextvars()
            await stream.detach()

        assert "session_id" not in seen
        assert "cycle_id" not in seen
        assert "role" not in seen

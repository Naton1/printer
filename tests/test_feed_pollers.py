"""Tests for the Tier-1 feed-poller registry."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from typing import cast
from unittest.mock import AsyncMock, MagicMock

import pytest
import structlog

from printer.agents.sleep.feed_pollers import (
    FEED_POLLERS,
    FeedCandidate,
    FeedPollResult,
    _kalshi_resolution_baseline,
    _poll_alpaca_news,
    _poll_kalshi_resolution,
    _poll_truth_social,
    _snippet,
)
from printer.agents.sleep.numeric_triggers import (
    AlpacaNewsFeedTrigger,
    KalshiResolutionFeedTrigger,
    TruthSocialFeedTrigger,
)
from printer.agents.sleep.trigger_eval import TierOneClients
from printer.mcp.tools.research.truth_social import TruthSocialPost
from printer.trading.models import NewsArticle
from printer.trading.prediction import Market, MarketStatus
from tests.helpers import NewsFixture


def _make_post(post_id: str, content: str = "Test post content") -> TruthSocialPost:
    return TruthSocialPost(
        id=post_id,
        created_at=datetime(2025, 5, 22, 18, 14, tzinfo=UTC),
        content_text=content,
        url=f"https://truthsocial.com/@realDonaldTrump/posts/{post_id}",
        is_reblog=False,
        media_urls=[],
    )


class _StubFeedClients:
    """Minimal TierOneClients stub: get_truth_social_stream / get_alpaca_news_stream."""

    def __init__(
        self,
        *,
        ts_stream: object | None = None,
        news_stream: object | None = None,
    ) -> None:
        self._ts_stream = ts_stream
        self._news_stream = news_stream
        self.acquired_accts: list[str] = []

    async def get_truth_social_stream(self, acct: str) -> object:
        assert self._ts_stream is not None
        self.acquired_accts.append(acct)
        return self._ts_stream

    async def get_alpaca_news_stream(self) -> object | None:
        return self._news_stream


def _make_stream(
    posts: list[TruthSocialPost] | None = None, exc: Exception | None = None
) -> AsyncMock:
    """Build an AsyncMock that mimics ``TruthSocialStream.get_posts_since``.

    ``cursor=None`` returns the newest post as baseline (or ``[]`` if no posts).
    Otherwise returns posts strictly newer than ``cursor`` (numeric id compare).
    """
    stream = AsyncMock()
    if exc is not None:
        stream.get_posts_since.side_effect = exc
        return stream
    items = posts or []

    async def _get_posts_since(cursor: str | None) -> list[TruthSocialPost]:
        if cursor is None:
            return items[:1]
        return [p for p in items if int(p.id) > int(cursor)]

    stream.get_posts_since.side_effect = _get_posts_since
    return stream


def _trigger() -> TruthSocialFeedTrigger:
    return TruthSocialFeedTrigger(acct="realDonaldTrump")


# ── _snippet helper ──────────────────────────────────────────────────────


class TestSnippet:
    def test_empty_returns_placeholder(self) -> None:
        assert _snippet("") == "<media-only>"

    def test_none_returns_placeholder(self) -> None:
        assert _snippet(None) == "<media-only>"

    def test_newlines_become_spaces(self) -> None:
        assert _snippet("line1\nline2\nline3") == "line1 line2 line3"

    def test_truncation_with_ellipsis(self) -> None:
        long = "x" * 500
        result = _snippet(long)
        assert len(result) <= 200
        assert result.endswith("…")


# ── _poll_truth_social ────────────────────────────────────────────────────


class TestPollTruthSocial:
    async def test_cold_start_establishes_baseline_no_fire(self) -> None:
        """First poll with cursor=None must not produce candidates."""
        stream = _make_stream(
            [
                _make_post("112345678901234567", "Existing post"),
                _make_post("112345678901234566", "Older post"),
            ]
        )
        clients = _StubFeedClients(ts_stream=stream)
        result = await _poll_truth_social(
            _trigger(),
            cursor=None,
            clients=cast(TierOneClients, clients),
            log=MagicMock(),
        )
        assert result.candidates == []  # baseline only
        assert result.new_cursor == "112345678901234567"

    async def test_cold_start_empty_timeline_keeps_none_cursor(self) -> None:
        """Zero-post account at cold-start leaves cursor=None — next tick will baseline."""
        stream = _make_stream([])
        clients = _StubFeedClients(ts_stream=stream)
        result = await _poll_truth_social(
            _trigger(),
            cursor=None,
            clients=cast(TierOneClients, clients),
            log=MagicMock(),
        )
        assert result.candidates == []
        assert result.new_cursor is None

    async def test_steady_state_no_new_posts(self) -> None:
        # Stream knows about the cursor post and nothing newer.
        stream = _make_stream([_make_post("112345678901234567", "Already-seen")])
        clients = _StubFeedClients(ts_stream=stream)
        result = await _poll_truth_social(
            _trigger(),
            cursor="112345678901234567",
            clients=cast(TierOneClients, clients),
            log=MagicMock(),
        )
        assert result.candidates == []
        assert result.new_cursor == "112345678901234567"

    async def test_steady_state_new_post_produces_candidate(self) -> None:
        stream = _make_stream([_make_post("112345678901234569", "Big tariff announcement")])
        clients = _StubFeedClients(ts_stream=stream)
        result = await _poll_truth_social(
            _trigger(),
            cursor="112345678901234567",
            clients=cast(TierOneClients, clients),
            log=MagicMock(),
        )
        assert len(result.candidates) == 1
        assert result.new_cursor == "112345678901234569"
        candidate = result.candidates[0]
        assert candidate.id == "112345678901234569"
        assert "Big tariff announcement" in candidate.relevance_text
        assert "Big tariff announcement" in candidate.reason

    async def test_multiple_new_posts_returns_all_newest_first(self) -> None:
        stream = _make_stream(
            [
                _make_post("112345678901234571", "Newest"),
                _make_post("112345678901234570", "Middle"),
                _make_post("112345678901234569", "Oldest of new"),
            ]
        )
        clients = _StubFeedClients(ts_stream=stream)
        result = await _poll_truth_social(
            _trigger(),
            cursor="112345678901234567",
            clients=cast(TierOneClients, clients),
            log=MagicMock(),
        )
        assert [c.id for c in result.candidates] == [
            "112345678901234571",
            "112345678901234570",
            "112345678901234569",
        ]
        assert result.new_cursor == "112345678901234571"

    async def test_passes_cursor_to_stream(self) -> None:
        stream = _make_stream([])
        clients = _StubFeedClients(ts_stream=stream)
        await _poll_truth_social(
            _trigger(),
            cursor="112000000000000000",
            clients=cast(TierOneClients, clients),
            log=MagicMock(),
        )
        stream.get_posts_since.assert_awaited_once_with("112000000000000000")

    async def test_acct_from_trigger(self) -> None:
        stream = _make_stream([])
        clients = _StubFeedClients(ts_stream=stream)
        trigger = TruthSocialFeedTrigger(acct="JDVance")
        await _poll_truth_social(
            trigger,
            cursor="42",
            clients=cast(TierOneClients, clients),
            log=MagicMock(),
        )
        assert clients.acquired_accts == ["JDVance"]

    async def test_default_acct_when_unspecified(self) -> None:
        stream = _make_stream([])
        clients = _StubFeedClients(ts_stream=stream)
        trigger = TruthSocialFeedTrigger()  # default acct
        await _poll_truth_social(
            trigger,
            cursor="42",
            clients=cast(TierOneClients, clients),
            log=MagicMock(),
        )
        assert clients.acquired_accts == ["realDonaldTrump"]

    async def test_media_only_post_skipped(self) -> None:
        """Text-less post → no candidate, but cursor still advances past it."""
        stream = _make_stream([_make_post("112345678901234999", content="")])
        clients = _StubFeedClients(ts_stream=stream)
        result = await _poll_truth_social(
            _trigger(),
            cursor="112345678901234567",
            clients=cast(TierOneClients, clients),
            log=MagicMock(),
        )
        assert result.candidates == []
        assert result.new_cursor == "112345678901234999"

    async def test_image_post_with_ocr_text_produces_candidate(self) -> None:
        """Once OCR populates content_text (upstream), image posts flow through."""
        ocr_marker = (
            "[image post — OCR summary below; full image via fetch_webpage https://x/i.jpg]\n"
            "GOLDEN DOME FOR THE WHITE HOUSE"
        )
        stream = _make_stream([_make_post("112345678901234999", content=ocr_marker)])
        clients = _StubFeedClients(ts_stream=stream)
        result = await _poll_truth_social(
            _trigger(),
            cursor="112345678901234567",
            clients=cast(TierOneClients, clients),
            log=MagicMock(),
        )
        assert len(result.candidates) == 1
        assert "GOLDEN DOME" in result.candidates[0].relevance_text

    async def test_whitespace_only_content_skipped(self) -> None:
        stream = _make_stream([_make_post("112345678901234999", content="   ")])
        clients = _StubFeedClients(ts_stream=stream)
        result = await _poll_truth_social(
            _trigger(),
            cursor="112345678901234567",
            clients=cast(TierOneClients, clients),
            log=MagicMock(),
        )
        assert result.candidates == []
        assert result.new_cursor == "112345678901234999"

    async def test_mixed_batch_keeps_text_skips_media_cursor_advances(self) -> None:
        """Media-only newest: cursor advances to it; older text post is the candidate."""
        stream = _make_stream(
            [
                _make_post("112345678901234999", content=""),  # newest, media-only
                _make_post("112345678901234998", content="Real policy statement"),
            ]
        )
        clients = _StubFeedClients(ts_stream=stream)
        result = await _poll_truth_social(
            _trigger(),
            cursor="112345678901234567",
            clients=cast(TierOneClients, clients),
            log=MagicMock(),
        )
        assert [c.id for c in result.candidates] == ["112345678901234998"]
        assert "Real policy statement" in result.candidates[0].relevance_text
        assert result.new_cursor == "112345678901234999"


# ── _poll_alpaca_news ─────────────────────────────────────────────────────


_NEWS_START = datetime(2026, 5, 23, 22, 0, tzinfo=UTC)


def _make_article(
    article_id: int,
    headline: str,
    created_at: datetime,
    *,
    summary: str = "",
    symbols: list[str] | None = None,
    source: str = "benzinga",
) -> NewsArticle:
    return NewsArticle(
        id=article_id,
        headline=headline,
        source=source,
        url=f"https://example.com/{article_id}",
        summary=summary,
        created_at=created_at,
        updated_at=created_at,
        symbols=symbols or [],
        author="",
        content=None,
    )


async def _poll_news(
    news: NewsFixture,
    trigger: AlpacaNewsFeedTrigger,
    cursor: str | None = _NEWS_START.isoformat(),
) -> FeedPollResult:
    """Poll as a watcher that started at ``_NEWS_START``, its spawn-time cursor."""
    return await _poll_alpaca_news(
        trigger,
        cursor=cursor,
        clients=cast(TierOneClients, _StubFeedClients(news_stream=news.stream)),
        log=MagicMock(),
    )


def _news_trigger(
    symbols: str | None = None,
    relevance_query: str | None = None,
) -> AlpacaNewsFeedTrigger:
    # Validator requires a relevance_query when there's no symbols filter
    # (unscoped firehose). Tests that don't care about gating still need to
    # satisfy the invariant — supply a placeholder when running the firehose.
    if not symbols and relevance_query is None:
        relevance_query = "test query"
    return AlpacaNewsFeedTrigger(symbols=symbols, relevance_query=relevance_query)


class TestPollAlpacaNews:
    async def test_no_news_stream_returns_empty(self) -> None:
        """When stock market data isn't configured, the poller no-ops gracefully."""
        clients = _StubFeedClients(news_stream=None)
        result = await _poll_alpaca_news(
            _news_trigger(),
            cursor=None,
            clients=cast(TierOneClients, clients),
            log=MagicMock(),
        )
        assert result.candidates == []
        assert result.new_cursor is None

    async def test_start_time_cursor_resolves_to_stream_position(self) -> None:
        news = NewsFixture(_NEWS_START)
        await news.fetch(
            _make_article(1001, "Before the start", _NEWS_START - timedelta(seconds=58)),
            advance=-55,
        )
        await news.fetch(
            _make_article(1002, "After the start", _NEWS_START + timedelta(seconds=3)), advance=65
        )

        result = await _poll_news(news, _news_trigger())

        assert [c.id for c in result.candidates] == ["1002"]
        assert result.new_cursor == "2"

    async def test_unseeded_stream_keeps_start_time_cursor(self) -> None:
        news = NewsFixture(_NEWS_START)
        news.feed.error = RuntimeError("alpaca down")
        await news.fetch()

        result = await _poll_news(news, _news_trigger())
        assert result == FeedPollResult(new_cursor=_NEWS_START.isoformat(), candidates=[])

        news.feed.error = None
        await news.fetch(
            _make_article(1001, "Before the start", _NEWS_START - timedelta(seconds=90)),
            _make_article(1002, "After the start", _NEWS_START + timedelta(seconds=4)),
        )
        result = await _poll_news(news, _news_trigger(), result.new_cursor)

        # Resolved at the watcher's own start, not at the head of the stream.
        assert [c.id for c in result.candidates] == ["1002"]
        assert result.new_cursor == "2"

    async def test_missing_cursor_is_rejected(self) -> None:
        news = await NewsFixture.seeded(_NEWS_START)
        with pytest.raises(ValueError, match="watcher's start time"):
            await _poll_news(news, _news_trigger(), None)

    async def test_late_item_reaches_scoped_and_unscoped_trigger_once(self) -> None:
        news = await NewsFixture.seeded(_NEWS_START)
        scoped, unscoped = _news_trigger(symbols="NVDA"), _news_trigger()
        await news.fetch(
            _make_article(
                9001,
                "Pulse",
                _NEWS_START + timedelta(seconds=3),
                symbols=["XYZ"],
                source="fiscal.ai",
            )
        )
        scoped_result = await _poll_news(news, scoped)
        unscoped_result = await _poll_news(news, unscoped)
        assert scoped_result.candidates == []
        assert [c.id for c in unscoped_result.candidates] == ["9001"]

        # Stamped four minutes before the pulse, visible only now.
        await news.fetch(
            _make_article(
                1001, "Nvidia news", _NEWS_START - timedelta(seconds=240), symbols=["NVDA"]
            )
        )
        scoped_result = await _poll_news(news, scoped, scoped_result.new_cursor)
        unscoped_result = await _poll_news(news, unscoped, unscoped_result.new_cursor)
        assert [c.id for c in scoped_result.candidates] == ["1001"]
        assert [c.id for c in unscoped_result.candidates] == ["1001"]

        await news.fetch()
        assert (await _poll_news(news, scoped, scoped_result.new_cursor)).candidates == []
        assert (await _poll_news(news, unscoped, unscoped_result.new_cursor)).candidates == []

    async def test_cursor_advances_past_unmatched_articles(self) -> None:
        news = await NewsFixture.seeded(_NEWS_START)
        trigger = _news_trigger(symbols="AAPL,TSLA")
        at = _NEWS_START + timedelta(seconds=3)
        await news.fetch(
            _make_article(5101, "About Microsoft", at, symbols=["MSFT"]),
            _make_article(5050, "About Google", at, symbols=["GOOGL"]),
        )
        result = await _poll_news(news, trigger)
        assert result.candidates == []
        assert result.new_cursor == "2"

        # Same second, lower id than the unmatched articles already passed.
        await news.fetch(_make_article(5049, "About Apple", at, symbols=["AAPL"]))
        result = await _poll_news(news, trigger, result.new_cursor)
        assert [c.id for c in result.candidates] == ["5049"]
        assert result.new_cursor == "3"

    async def test_symbol_filter_drops_unmatched_articles(self) -> None:
        news = await NewsFixture.seeded(_NEWS_START)
        at = _NEWS_START + timedelta(seconds=3)
        await news.fetch(
            _make_article(1003, "About Apple", at, symbols=["AAPL"]),
            _make_article(1002, "About Microsoft", at, symbols=["MSFT"]),
        )
        result = await _poll_news(news, _news_trigger(symbols="AAPL,TSLA"))
        assert [c.id for c in result.candidates] == ["1003"]

    async def test_symbol_filter_case_insensitive(self) -> None:
        news = await NewsFixture.seeded(_NEWS_START)
        await news.fetch(
            _make_article(1002, "About Apple", _NEWS_START + timedelta(seconds=3), symbols=["aapl"])
        )
        result = await _poll_news(news, _news_trigger(symbols="AAPL"))
        assert [c.id for c in result.candidates] == ["1002"]

    async def test_no_symbols_returns_all_articles_newest_first(self) -> None:
        news = await NewsFixture.seeded(_NEWS_START)
        await news.fetch(
            _make_article(1002, "About Microsoft", _NEWS_START + timedelta(seconds=2)),
            _make_article(1003, "About Apple", _NEWS_START + timedelta(seconds=3)),
        )
        result = await _poll_news(news, _news_trigger())  # firehose
        assert [c.id for c in result.candidates] == ["1003", "1002"]

    async def test_candidate_relevance_text_combines_headline_and_summary(self) -> None:
        news = await NewsFixture.seeded(_NEWS_START)
        await news.fetch(
            _make_article(
                1002,
                "Powell signals rate hike",
                _NEWS_START + timedelta(seconds=3),
                summary="The Fed chair indicated tighter policy ahead.",
                symbols=["SPY"],
            )
        )
        result = await _poll_news(news, _news_trigger())
        candidate = result.candidates[0]
        assert "Powell signals rate hike" in candidate.relevance_text
        assert "Fed chair" in candidate.relevance_text
        assert candidate.id == "1002"
        assert "benzinga" in candidate.reason
        # The advisor's evidence carries the article summary, not just the headline.
        assert candidate.summary == (
            "benzinga — Powell signals rate hike: "
            "The Fed chair indicated tighter policy ahead. [SPY]"
        )

    async def test_candidate_without_article_summary_shows_headline_only(self) -> None:
        # The article has content (the feed returns it) but an empty summary.
        news = await NewsFixture.seeded(_NEWS_START)
        await news.fetch(
            _make_article(1002, "Powell signals rate hike", _NEWS_START + timedelta(seconds=3))
        )
        result = await _poll_news(news, _news_trigger())
        assert result.candidates[0].summary == "benzinga — Powell signals rate hike"


# ── Registry shape ───────────────────────────────────────────────────────


class TestFeedPollersRegistry:
    def test_truth_social_registered(self) -> None:
        from printer.support.types import FeedSource

        assert FeedSource.TRUTH_SOCIAL in FEED_POLLERS
        assert FEED_POLLERS[FeedSource.TRUTH_SOCIAL] is _poll_truth_social

    def test_alpaca_news_registered(self) -> None:
        from printer.support.types import FeedSource

        assert FeedSource.ALPACA_NEWS in FEED_POLLERS
        assert FEED_POLLERS[FeedSource.ALPACA_NEWS] is _poll_alpaca_news

    def test_every_feed_source_has_a_poller(self) -> None:
        """Adding a FeedSource without a poller is a CI failure."""
        from printer.support.types import FeedSource

        for source in FeedSource:
            assert source in FEED_POLLERS, f"missing poller for {source!r}"


# ── FeedPollResult / FeedCandidate shape ─────────────────────────────────


class TestFeedPollResult:
    def test_frozen_dataclass(self) -> None:
        result = FeedPollResult(new_cursor="abc", candidates=[])
        with pytest.raises(AttributeError):
            result.new_cursor = "xyz"  # type: ignore[misc]

    def test_no_candidates_with_unchanged_cursor(self) -> None:
        result = FeedPollResult(new_cursor=None, candidates=[])
        assert result.candidates == []
        assert result.new_cursor is None


class TestFeedCandidate:
    def test_frozen(self) -> None:
        c = FeedCandidate(id="x", relevance_text="t", reason="r", summary="s")
        with pytest.raises(AttributeError):
            c.id = "y"  # type: ignore[misc]


class TestAlpacaNewsFeedTriggerValidation:
    """The AlpacaNewsFeedTrigger validator must reject the firehose without
    a relevance gate — every Benzinga article would otherwise hit the
    advisor and stall the feed loop."""

    def test_rejects_firehose_without_relevance_query(self) -> None:
        with pytest.raises(ValueError, match="alpaca_news without symbols requires"):
            AlpacaNewsFeedTrigger()

    def test_rejects_firehose_with_whitespace_only_symbols(self) -> None:
        with pytest.raises(ValueError, match="alpaca_news without symbols requires"):
            AlpacaNewsFeedTrigger(symbols="   ")

    def test_rejects_firehose_with_empty_relevance_query(self) -> None:
        # Empty string is falsy → ``feed_loop`` would skip gate construction,
        # so the validator must treat "" as no gate.
        with pytest.raises(ValueError, match="alpaca_news without symbols requires"):
            AlpacaNewsFeedTrigger(relevance_query="")

    def test_rejects_firehose_with_whitespace_only_relevance_query(self) -> None:
        with pytest.raises(ValueError, match="alpaca_news without symbols requires"):
            AlpacaNewsFeedTrigger(relevance_query="   ")

    def test_accepts_firehose_with_relevance_query(self) -> None:
        t = AlpacaNewsFeedTrigger(relevance_query="Federal Reserve news")
        assert t.relevance_query == "Federal Reserve news"
        assert t.symbols is None

    def test_accepts_symbols_without_query(self) -> None:
        t = AlpacaNewsFeedTrigger(symbols="AAPL,TSLA")
        assert t.relevance_query is None

    def test_accepts_symbols_and_query(self) -> None:
        t = AlpacaNewsFeedTrigger(symbols="AAPL", relevance_query="earnings")
        assert t.symbols == "AAPL"

    def test_truth_social_unaffected_by_validator(self) -> None:
        # Curated source, no relevance_query needed.
        t = TruthSocialFeedTrigger(acct="realDonaldTrump")
        assert t.relevance_query is None


class TestRelevanceQueryNormalization:
    """The shared field validator strips relevance_query and maps blank to None,
    so downstream ``if trigger.relevance_query`` gate checks see a real query
    or nothing — never a whitespace shell."""

    def test_whitespace_only_becomes_none(self) -> None:
        t = TruthSocialFeedTrigger(acct="realDonaldTrump", relevance_query="   ")
        assert t.relevance_query is None

    def test_surrounding_whitespace_stripped(self) -> None:
        t = AlpacaNewsFeedTrigger(symbols="AAPL", relevance_query="  earnings beat  ")
        assert t.relevance_query == "earnings beat"


class TestAdvisorFailOpenPolicy:
    """News-like feeds fail closed on advisor error; event-fact feeds fail open."""

    def test_news_like_feeds_fail_closed(self) -> None:
        assert AlpacaNewsFeedTrigger(symbols="AAPL").advisor_fail_open is False
        assert TruthSocialFeedTrigger().advisor_fail_open is False

    def test_kalshi_resolution_fails_open(self) -> None:
        assert KalshiResolutionFeedTrigger(tickers="KXFED-25DEC").advisor_fail_open is True


def _kalshi_market(ticker: str, status: MarketStatus, result: str = "") -> Market:
    return Market(ticker=ticker, status=status, result=result)


class _StubPredictionClients:
    """Minimal TierOneClients stub exposing a prediction broker."""

    def __init__(self, markets: dict[str, Market] | None) -> None:
        self._markets = markets

    async def get_prediction_broker(self) -> object | None:
        if self._markets is None:
            return None
        broker = MagicMock()
        broker.get_markets_by_tickers = AsyncMock(return_value=self._markets)
        return broker


def _resolution_trigger(tickers: str = "KXFED-25DEC,KXCPI-25NOV") -> KalshiResolutionFeedTrigger:
    return KalshiResolutionFeedTrigger(tickers=tickers)


class TestPollKalshiResolution:
    async def _poll(self, markets: dict[str, Market] | None, cursor: str | None) -> FeedPollResult:
        return await _poll_kalshi_resolution(
            trigger=_resolution_trigger(),
            cursor=cursor,
            clients=cast(TierOneClients, _StubPredictionClients(markets)),
            log=structlog.get_logger(),
        )

    async def test_cold_start_baselines_without_firing(self) -> None:
        # Already-resolved markets at spawn never fire — they resolved before the watch.
        result = await self._poll(
            {
                "KXFED-25DEC": _kalshi_market("KXFED-25DEC", MarketStatus.ACTIVE),
                "KXCPI-25NOV": _kalshi_market("KXCPI-25NOV", MarketStatus.FINALIZED, "yes"),
            },
            cursor=None,
        )
        assert result.candidates == []
        assert result.new_cursor is not None
        assert json.loads(result.new_cursor) == {
            "KXFED-25DEC": "active",
            "KXCPI-25NOV": "finalized",
        }

    async def test_transition_to_resolved_fires_with_result(self) -> None:
        cursor = json.dumps({"KXFED-25DEC": "active", "KXCPI-25NOV": "finalized"})
        result = await self._poll(
            {
                "KXFED-25DEC": _kalshi_market("KXFED-25DEC", MarketStatus.DETERMINED, "no"),
                "KXCPI-25NOV": _kalshi_market("KXCPI-25NOV", MarketStatus.FINALIZED, "yes"),
            },
            cursor=cursor,
        )
        # Only the fresh transition fires; the already-finalized market stays quiet.
        assert len(result.candidates) == 1
        candidate = result.candidates[0]
        assert candidate.id == "KXFED-25DEC:determined"
        assert "result: no" in candidate.reason
        assert result.new_cursor is not None
        assert json.loads(result.new_cursor)["KXFED-25DEC"] == "determined"

    async def test_determined_to_finalized_does_not_refire(self) -> None:
        cursor = json.dumps({"KXFED-25DEC": "determined", "KXCPI-25NOV": "active"})
        result = await self._poll(
            {
                "KXFED-25DEC": _kalshi_market("KXFED-25DEC", MarketStatus.FINALIZED, "no"),
                "KXCPI-25NOV": _kalshi_market("KXCPI-25NOV", MarketStatus.ACTIVE),
            },
            cursor=cursor,
        )
        assert result.candidates == []

    async def test_omitted_ticker_keeps_prior_status(self) -> None:
        # A transient API miss must not manufacture a later "transition".
        cursor = json.dumps({"KXFED-25DEC": "active", "KXCPI-25NOV": "active"})
        result = await self._poll(
            {"KXFED-25DEC": _kalshi_market("KXFED-25DEC", MarketStatus.ACTIVE)},
            cursor=cursor,
        )
        assert result.candidates == []
        assert result.new_cursor is not None
        assert json.loads(result.new_cursor)["KXCPI-25NOV"] == "active"

    async def test_no_broker_keeps_cursor(self) -> None:
        cursor = json.dumps({"KXFED-25DEC": "active"})
        result = await self._poll(None, cursor=cursor)
        assert result.candidates == []
        assert result.new_cursor == cursor

    async def test_ticker_omitted_at_baseline_never_fires_when_already_resolved(self) -> None:
        # Baseline tick: API omits KXCPI-25NOV entirely.
        first = await self._poll(
            {"KXFED-25DEC": _kalshi_market("KXFED-25DEC", MarketStatus.ACTIVE)},
            cursor=None,
        )
        assert first.candidates == []

        # Next tick: the omitted ticker appears, already finalized long ago.
        second = await self._poll(
            {
                "KXFED-25DEC": _kalshi_market("KXFED-25DEC", MarketStatus.ACTIVE),
                "KXCPI-25NOV": _kalshi_market("KXCPI-25NOV", MarketStatus.FINALIZED, "yes"),
            },
            cursor=first.new_cursor,
        )
        assert second.candidates == []
        assert second.new_cursor is not None
        assert json.loads(second.new_cursor)["KXCPI-25NOV"] == "finalized"

    def test_trigger_requires_tickers(self) -> None:
        with pytest.raises(ValueError, match="at least one market ticker"):
            KalshiResolutionFeedTrigger(tickers="  ,  ")


class TestKalshiResolutionBaseline:
    async def _baseline(self, markets: dict[str, Market] | None) -> str | None:
        return await _kalshi_resolution_baseline(
            _resolution_trigger(),
            cast(TierOneClients, _StubPredictionClients(markets)),
            "2026-01-01T00:00:00+00:00",
            structlog.get_logger(),
        )

    async def test_market_already_resolved_at_spawn_fires_on_first_poll(self) -> None:
        # The watch's condition is already true — waking immediately beats
        # silently baselining the resolution away.
        markets = {
            "KXFED-25DEC": _kalshi_market("KXFED-25DEC", MarketStatus.DETERMINED, "yes"),
            "KXCPI-25NOV": _kalshi_market("KXCPI-25NOV", MarketStatus.ACTIVE),
        }
        cursor = await self._baseline(markets)
        assert cursor is not None
        assert json.loads(cursor) == {"KXFED-25DEC": "active", "KXCPI-25NOV": "active"}

        result = await _poll_kalshi_resolution(
            trigger=_resolution_trigger(),
            cursor=cursor,
            clients=cast(TierOneClients, _StubPredictionClients(markets)),
            log=structlog.get_logger(),
        )
        assert [c.id for c in result.candidates] == ["KXFED-25DEC:determined"]
        assert "result: yes" in result.candidates[0].reason

    async def test_unresolved_statuses_recorded_as_is(self) -> None:
        markets = {
            "KXFED-25DEC": _kalshi_market("KXFED-25DEC", MarketStatus.CLOSED),
            "KXCPI-25NOV": _kalshi_market("KXCPI-25NOV", MarketStatus.ACTIVE),
        }
        cursor = await self._baseline(markets)
        assert cursor is not None
        assert json.loads(cursor) == {"KXFED-25DEC": "closed", "KXCPI-25NOV": "active"}

    async def test_no_broker_returns_none(self) -> None:
        assert await self._baseline(None) is None

    async def test_empty_fetch_returns_none(self) -> None:
        assert await self._baseline({}) is None

    async def test_fetch_error_returns_none(self) -> None:
        clients = MagicMock()
        clients.get_prediction_broker = AsyncMock(side_effect=RuntimeError("kalshi down"))
        cursor = await _kalshi_resolution_baseline(
            _resolution_trigger(),
            cast(TierOneClients, clients),
            "2026-01-01T00:00:00+00:00",
            structlog.get_logger(),
        )
        assert cursor is None

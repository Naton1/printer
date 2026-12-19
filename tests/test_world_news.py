"""Tests for the world-news RSS fetcher and prompt formatter."""

from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest

import printer.trading.world_news as wn_mod
from printer.prompts.builder import _format_world_headlines
from printer.trading.world_news import (
    WorldHeadline,
    _merge_and_rank,
    _normalize_title,
    _parse_rss,
    fetch_world_headlines,
)


@pytest.fixture(autouse=True)
def _clear_cache() -> None:
    wn_mod._cache.clear()


def _rss(*items: tuple[str, str]) -> bytes:
    """Build a minimal RSS 2.0 feed body with (title, pubDate) items."""
    body = ['<?xml version="1.0"?><rss version="2.0"><channel>']
    for title, pub in items:
        body.append(f"<item><title>{title}</title><pubDate>{pub}</pubDate></item>")
    body.append("</channel></rss>")
    return "".join(body).encode()


# ── Parser ─────────────────────────────────────────────────────────────────


class TestParseRss:
    def test_parses_items(self) -> None:
        data = _rss(
            ("Markets rally on Fed signal - CNBC", "Wed, 06 May 2026 14:00:00 GMT"),
            ("Oil retreats - Reuters", "Wed, 06 May 2026 13:30:00 GMT"),
        )
        out = _parse_rss(data)
        assert len(out) == 2
        assert out[0].title == "Markets rally on Fed signal - CNBC"
        assert out[0].published_at == datetime(2026, 5, 6, 14, 0, tzinfo=UTC)

    def test_skips_items_missing_title_or_date(self) -> None:
        data = b"""<?xml version="1.0"?><rss version="2.0"><channel>
            <item><title>Has title</title><pubDate>Wed, 06 May 2026 14:00:00 GMT</pubDate></item>
            <item><title></title><pubDate>Wed, 06 May 2026 13:00:00 GMT</pubDate></item>
            <item><title>Missing date</title></item>
            </channel></rss>"""
        out = _parse_rss(data)
        assert len(out) == 1
        assert out[0].title == "Has title"

    def test_skips_unparseable_pubdate(self) -> None:
        data = _rss(
            ("Good", "Wed, 06 May 2026 14:00:00 GMT"),
            ("Bad date", "not a real date"),
        )
        out = _parse_rss(data)
        assert len(out) == 1
        assert out[0].title == "Good"


# ── Dedup / merge ──────────────────────────────────────────────────────────


class TestMergeAndRank:
    def test_normalize_strips_source_suffix(self) -> None:
        assert _normalize_title("Markets rally on Fed signal - CNBC") == (
            "markets rally on fed signal"
        )
        assert _normalize_title("STOCKS UP") == "stocks up"

    def test_dedup_across_feeds(self) -> None:
        now = datetime(2026, 5, 6, 16, 0, tzinfo=UTC)
        feed_a = [
            WorldHeadline(
                published_at=now - timedelta(minutes=5),
                title="Oil retreats on Iran progress - CNBC",
            ),
        ]
        feed_b = [
            WorldHeadline(
                published_at=now - timedelta(minutes=10),
                title="Oil retreats on Iran progress - Reuters",
            ),
        ]
        merged = _merge_and_rank([feed_a, feed_b], now)
        assert len(merged) == 1

    def test_drops_stale_headlines(self) -> None:
        now = datetime(2026, 5, 6, 16, 0, tzinfo=UTC)
        feed = [
            WorldHeadline(published_at=now - timedelta(hours=2), title="Recent - X"),
            WorldHeadline(published_at=now - timedelta(hours=48), title="Stale - X"),
        ]
        merged = _merge_and_rank([feed], now)
        assert [h.title for h in merged] == ["Recent - X"]

    def test_orders_newest_first(self) -> None:
        now = datetime(2026, 5, 6, 16, 0, tzinfo=UTC)
        feed = [
            WorldHeadline(published_at=now - timedelta(hours=3), title="Older - X"),
            WorldHeadline(published_at=now - timedelta(minutes=15), title="Newer - X"),
        ]
        merged = _merge_and_rank([feed], now)
        assert [h.title for h in merged] == ["Newer - X", "Older - X"]

    def test_caps_at_max_headlines(self) -> None:
        now = datetime(2026, 5, 6, 16, 0, tzinfo=UTC)
        feed = [
            WorldHeadline(
                published_at=now - timedelta(minutes=i),
                title=f"Story {i} - Source",
            )
            for i in range(20)
        ]
        merged = _merge_and_rank([feed], now)
        assert len(merged) == 10

    def test_skips_failed_feed(self) -> None:
        now = datetime(2026, 5, 6, 16, 0, tzinfo=UTC)
        good = [WorldHeadline(published_at=now, title="Good - X")]
        merged = _merge_and_rank([good, RuntimeError("feed died")], now)
        assert [h.title for h in merged] == ["Good - X"]


# ── Top-level fetcher ──────────────────────────────────────────────────────


class TestFetchWorldHeadlines:
    @pytest.mark.anyio
    async def test_returns_merged_headlines(self, monkeypatch: pytest.MonkeyPatch) -> None:
        async def fake_get(self: object, url: str, **kwargs: Any) -> httpx.Response:
            now_str = datetime.now(UTC).strftime("%a, %d %b %Y %H:%M:%S GMT")
            tag = "BUSINESS" if "BUSINESS" in url else "WORLD"
            body = _rss(
                (f"{tag} headline 1", now_str),
                (f"{tag} headline 2", now_str),
            )
            return httpx.Response(200, content=body, request=httpx.Request("GET", url))

        monkeypatch.setattr(httpx.AsyncClient, "get", fake_get)
        out = await fetch_world_headlines()
        assert out is not None
        assert len(out) == 4
        titles = [h.title for h in out]
        assert "BUSINESS headline 1" in titles
        assert "WORLD headline 1" in titles

    @pytest.mark.anyio
    async def test_partial_failure_returns_remaining(self, monkeypatch: pytest.MonkeyPatch) -> None:
        async def flaky_get(self: object, url: str, **kwargs: Any) -> httpx.Response:
            if "WORLD" in url:
                raise httpx.ConnectError("WORLD feed down")
            now_str = datetime.now(UTC).strftime("%a, %d %b %Y %H:%M:%S GMT")
            body = _rss(("Business headline", now_str))
            return httpx.Response(200, content=body, request=httpx.Request("GET", url))

        monkeypatch.setattr(httpx.AsyncClient, "get", flaky_get)
        out = await fetch_world_headlines()
        assert out is not None
        assert any("Business headline" in h.title for h in out)

    @pytest.mark.anyio
    async def test_total_failure_no_cache_returns_none(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def dead_get(self: object, url: str, **kwargs: Any) -> httpx.Response:
            raise httpx.ConnectError("network down")

        monkeypatch.setattr(httpx.AsyncClient, "get", dead_get)
        out = await fetch_world_headlines()
        assert out is None

    @pytest.mark.anyio
    async def test_total_failure_returns_cached(self, monkeypatch: pytest.MonkeyPatch) -> None:
        async def good_get(self: object, url: str, **kwargs: Any) -> httpx.Response:
            now_str = datetime.now(UTC).strftime("%a, %d %b %Y %H:%M:%S GMT")
            body = _rss(("Headline", now_str))
            return httpx.Response(200, content=body, request=httpx.Request("GET", url))

        monkeypatch.setattr(httpx.AsyncClient, "get", good_get)
        first = await fetch_world_headlines()
        assert first is not None

        # Force cache stale, then break network
        wn_mod._cache._at = datetime.now(UTC) - timedelta(hours=1)

        async def dead_get(self: object, url: str, **kwargs: Any) -> httpx.Response:
            raise httpx.ConnectError("network down")

        monkeypatch.setattr(httpx.AsyncClient, "get", dead_get)
        second = await fetch_world_headlines()
        assert second is not None
        assert second == first

    @pytest.mark.anyio
    async def test_fresh_cache_skips_fetch(self, monkeypatch: pytest.MonkeyPatch) -> None:
        call_count = 0

        async def counting_get(self: object, url: str, **kwargs: Any) -> httpx.Response:
            nonlocal call_count
            call_count += 1
            now_str = datetime.now(UTC).strftime("%a, %d %b %Y %H:%M:%S GMT")
            body = _rss(("Headline", now_str))
            return httpx.Response(200, content=body, request=httpx.Request("GET", url))

        monkeypatch.setattr(httpx.AsyncClient, "get", counting_get)
        first = await fetch_world_headlines()
        assert first is not None
        first_calls = call_count

        second = await fetch_world_headlines()
        assert second is first
        assert call_count == first_calls


# ── Formatter ──────────────────────────────────────────────────────────────


class TestFormatWorldHeadlines:
    def test_renders_with_age_tags(self) -> None:
        now = datetime.now(UTC)
        headlines = [
            WorldHeadline(
                published_at=now - timedelta(minutes=5),
                title="Recent story - Source",
            ),
            WorldHeadline(
                published_at=now - timedelta(hours=3),
                title="Older story - Source",
            ),
        ]
        out = _format_world_headlines(headlines)
        assert "Recent headlines" in out
        assert "5m: Recent story - Source" in out
        assert "3h 0m: Older story - Source" in out

"""Tests for market data parsing and conversion logic."""

import asyncio
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any
from unittest.mock import AsyncMock, patch
from zoneinfo import ZoneInfo

import pytest

from printer.brokers.alpaca.client import AlpacaAPIError
from printer.brokers.alpaca.data_common import (
    parse_bar,
    parse_news,
    parse_quote,
    parse_snapshot,
    parse_timeframe,
)
from printer.brokers.alpaca.market_data import _parse_active, _parse_mover
from printer.trading.models import MarketSnapshot
from tests.helpers import make_settings
from tests.helpers import mock_response as _mock_response


class TestParseTimeframe:
    def test_minute_formats(self) -> None:
        assert parse_timeframe("1min") == "1Min"
        assert parse_timeframe("1minute") == "1Min"

    def test_hour_formats(self) -> None:
        assert parse_timeframe("1hour") == "1Hour"
        assert parse_timeframe("1h") == "1Hour"

    def test_day_formats(self) -> None:
        assert parse_timeframe("1day") == "1Day"
        assert parse_timeframe("1d") == "1Day"
        assert parse_timeframe("day") == "1Day"

    def test_week_formats(self) -> None:
        assert parse_timeframe("1week") == "1Week"
        assert parse_timeframe("1w") == "1Week"
        assert parse_timeframe("week") == "1Week"

    def test_month_formats(self) -> None:
        assert parse_timeframe("1month") == "1Month"
        assert parse_timeframe("month") == "1Month"

    def test_case_insensitive(self) -> None:
        assert parse_timeframe("1Day") == "1Day"
        assert parse_timeframe("1DAY") == "1Day"
        assert parse_timeframe("1Hour") == "1Hour"
        assert parse_timeframe("WEEK") == "1Week"

    def test_invalid_timeframe_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match="Unknown timeframe"):
            parse_timeframe("2day")

    def test_invalid_timeframe_lists_valid_options(self) -> None:
        with pytest.raises(ValueError, match="Valid:"):
            parse_timeframe("invalid")


# ── Converter functions ─────────────────────────────────────────────────────

_NOW = datetime(2024, 6, 15, 14, 30, tzinfo=UTC).isoformat()

_ET = ZoneInfo("America/New_York")
_DAYTIME_NOW = datetime(2026, 6, 24, 10, 0, tzinfo=_ET)  # 10:00 ET regular session
_OVERNIGHT_NOW = datetime(2026, 6, 24, 22, 0, tzinfo=_ET)  # 22:00 ET, inside 20:00-04:00


def _mock_quote_data(**overrides: object) -> dict[str, object]:
    defaults = {
        "bp": 149.50,
        "ap": 150.10,
        "bs": 200,
        "as": 100,
        "t": _NOW,
    }
    defaults.update(overrides)
    return defaults


def _mock_bar_data(**overrides: object) -> dict[str, object]:
    defaults = {
        "t": _NOW,
        "o": 148.00,
        "h": 151.00,
        "l": 147.50,
        "c": 150.00,
        "v": 1_000_000,
        "vw": 149.75,
    }
    defaults.update(overrides)
    return defaults


class TestConvertQuote:
    def test_all_fields_mapped(self) -> None:
        q = parse_quote("AAPL", _mock_quote_data())
        assert q.symbol == "AAPL"
        assert q.bid_price == Decimal("149.5")
        assert q.ask_price == Decimal("150.1")
        assert q.bid_size == Decimal("200")
        assert q.ask_size == Decimal("100")

    def test_decimal_precision(self) -> None:
        q = parse_quote("MSFT", _mock_quote_data(bp=123.4567))
        assert q.bid_price == Decimal("123.4567")

    def test_mid_price_two_sided(self) -> None:
        q = parse_quote("AAPL", _mock_quote_data(bp=149.5, ap=150.1))
        assert q.mid_price == Decimal("149.8000")

    def test_mid_price_one_sided_returns_surviving_side(self) -> None:
        # IEX returns a zero ask after the close — averaging against 0 would
        # halve the price into risk estimates and watcher triggers.
        q = parse_quote("SPY", _mock_quote_data(bp=642.52, ap=0))
        assert q.mid_price == Decimal("642.5200")
        q = parse_quote("SPY", _mock_quote_data(bp=0, ap=642.60))
        assert q.mid_price == Decimal("642.6000")

    @pytest.mark.parametrize(
        ("symbol", "bid", "ask", "mid"),
        [
            ("PEPE/USD", "0.000003964", "0.000003967", "0.0000039655"),
            ("PEPE/USD", "0.000003964", "0", "0.000003964"),
            ("DOGE/USD", "0.050912", "0.05093", "0.050921"),
            ("BTC/USD", "50441.12345", "50441.12365", "50441.1236"),
            ("SNDL", "0.05091", "0.05093", "0.0509"),
        ],
    )
    def test_mid_price_of_a_coin_under_a_dollar_is_whole(
        self, symbol: str, bid: str, ask: str, mid: str
    ) -> None:
        """At 4 decimals a coin priced in millionths of a dollar has a mid of zero, which a
        price trigger reads as no quote."""
        q = parse_quote(symbol, _mock_quote_data(bp=bid, ap=ask))
        snap = MarketSnapshot(symbol=symbol, bid_price=q.bid_price, ask_price=q.ask_price)
        assert q.mid_price == snap.mid_price == Decimal(mid)

    def test_mid_price_empty_book_is_zero(self) -> None:
        q = parse_quote("HALTED", _mock_quote_data(bp=0, ap=0))
        assert q.mid_price == Decimal("0.0000")


class TestConvertBar:
    def test_all_fields_mapped(self) -> None:
        b = parse_bar("AAPL", _mock_bar_data())
        assert b.symbol == "AAPL"
        assert b.open == Decimal("148.0")
        assert b.high == Decimal("151.0")
        assert b.low == Decimal("147.5")
        assert b.close == Decimal("150.0")
        assert b.volume == Decimal("1000000")
        assert b.vwap == Decimal("149.75")

    def test_none_vwap(self) -> None:
        b = parse_bar("AAPL", _mock_bar_data(vw=None))
        assert b.vwap is None


class TestConvertNews:
    def test_all_fields_mapped(self) -> None:
        article = {
            "id": 42,
            "headline": "AAPL beats earnings",
            "source": "Benzinga",
            "url": "https://example.com/news/42",
            "summary": "Apple reported strong Q3 results",
            "created_at": _NOW,
            "updated_at": _NOW,
            "symbols": ["AAPL"],
            "author": "Jane Doe",
        }
        n = parse_news(article)
        assert n.id == 42
        assert n.headline == "AAPL beats earnings"
        assert n.source == "Benzinga"
        assert n.url == "https://example.com/news/42"
        assert n.summary == "Apple reported strong Q3 results"
        assert n.symbols == ["AAPL"]
        assert n.author == "Jane Doe"

    def test_none_symbols_defaults_empty(self) -> None:
        article = {
            "id": 1,
            "headline": "Market news",
            "source": "Reuters",
            "url": None,
            "summary": "Summary",
            "created_at": _NOW,
            "updated_at": _NOW,
            "symbols": None,
            "author": None,
        }
        n = parse_news(article)
        assert n.symbols == []
        assert n.author == ""

    def test_content_mapped_when_present(self) -> None:
        article = {
            "id": 1,
            "headline": "News",
            "source": "Benzinga",
            "summary": "Summary",
            "created_at": _NOW,
            "updated_at": _NOW,
            "content": "<p>Full article text</p>",
        }
        n = parse_news(article)
        assert n.content == "<p>Full article text</p>"

    def test_content_none_when_absent(self) -> None:
        article = {
            "id": 1,
            "headline": "News",
            "source": "Benzinga",
            "summary": "Summary",
            "created_at": _NOW,
            "updated_at": _NOW,
        }
        n = parse_news(article)
        assert n.content is None


class TestConvertSnapshot:
    def test_full_snapshot(self) -> None:
        snap = {
            "latestTrade": {"p": 150.25, "s": 100, "t": _NOW},
            "latestQuote": {"bp": 150.00, "ap": 150.50, "bs": 200, "as": 150, "t": _NOW},
            "minuteBar": _mock_bar_data(),
            "dailyBar": _mock_bar_data(c=151.00),
            "prevDailyBar": _mock_bar_data(c=148.00),
        }
        s = parse_snapshot("AAPL", snap)
        assert s.symbol == "AAPL"
        assert s.latest_trade_price == Decimal("150.25")
        assert s.latest_trade_size == Decimal("100")
        assert s.bid_price == Decimal("150.0")
        assert s.ask_price == Decimal("150.5")
        assert s.latest_quote_timestamp is not None
        assert s.minute_bar is not None
        assert s.daily_bar is not None
        assert s.previous_daily_bar is not None

    def test_minimal_snapshot(self) -> None:
        snap: dict[str, object] = {}
        s = parse_snapshot("SPY", snap)
        assert s.symbol == "SPY"
        assert s.latest_trade_price is None
        assert s.bid_price is None
        assert s.minute_bar is None


class TestConvertMover:
    def test_all_fields_mapped(self) -> None:
        m = {"symbol": "NVDA", "percent_change": 5.2, "change": 3.50, "price": 70.80}
        result = _parse_mover(m)
        assert result.symbol == "NVDA"
        assert result.percent_change == Decimal("5.2")
        assert result.change == Decimal("3.5")
        assert result.price == Decimal("70.8")


class TestConvertActive:
    def test_all_fields_mapped(self) -> None:
        a = {"symbol": "TSLA", "volume": 50_000_000, "trade_count": 1_200_000}
        result = _parse_active(a)
        assert result.symbol == "TSLA"
        assert result.volume == Decimal("50000000")
        assert result.trade_count == 1_200_000


# ── MarketDataClient retry ─────────────────────────────────────────────────


def _make_md_client_at(now: datetime = _DAYTIME_NOW):
    from printer.brokers.alpaca.market_data import MarketDataClient

    # Pin the clock so feed-selection tests are deterministic regardless of when the
    # suite runs (the default now_fn would pick the overnight feed at night).
    with patch("printer.brokers.alpaca.data_common.httpx.AsyncClient"):
        return MarketDataClient(make_settings(), now_fn=lambda: now)


# Daytime-pinned default; used widely by the non-overnight tests below.
_make_market_data_client = _make_md_client_at


def _sent_params(mock: AsyncMock, call_index: int = -1) -> dict[str, Any]:
    """The query params of one recorded HTTP GET."""
    params: dict[str, Any] = mock.call_args_list[call_index].kwargs["params"]
    return params


class TestMarketDataErrorHandling:
    """Verify error propagation for missing symbols and HTTP errors."""

    async def test_get_latest_quote_missing_symbol_raises(self) -> None:
        client = _make_market_data_client()
        client._http.get = AsyncMock(return_value=_mock_response(json_data={"quotes": {}}))
        with pytest.raises(ValueError, match="No quote data"):
            await client.get_latest_quote("INVALID")

    async def test_get_latest_quotes_missing_symbols_returns_partial(self) -> None:
        client = _make_market_data_client()
        client._http.get = AsyncMock(
            return_value=_mock_response(
                json_data={
                    "quotes": {"AAPL": {"bp": 150, "ap": 151, "bs": 100, "as": 50, "t": _NOW}}
                }
            )
        )
        result = await client.get_latest_quotes(["AAPL", "INVALID"])
        assert len(result) == 1
        assert result[0].symbol == "AAPL"

    async def test_get_latest_quotes_all_missing_returns_empty(self) -> None:
        client = _make_market_data_client()
        client._http.get = AsyncMock(return_value=_mock_response(json_data={"quotes": {}}))
        result = await client.get_latest_quotes(["INVALID1", "INVALID2"])
        assert result == []

    async def test_get_bars_missing_symbol_returns_empty(self) -> None:
        client = _make_market_data_client()
        client._http.get = AsyncMock(return_value=_mock_response(json_data={"bars": {}}))
        result = await client.get_bars("INVALID")
        assert result == []

    async def test_get_snapshot_missing_symbol_raises(self) -> None:
        client = _make_market_data_client()
        client._http.get = AsyncMock(return_value=_mock_response(json_data={}))
        with pytest.raises(ValueError, match="No snapshot data"):
            await client.get_snapshot("INVALID")

    async def test_4xx_response_raises_alpaca_error(self) -> None:
        from printer.brokers.alpaca.client import AlpacaAPIError

        client = _make_market_data_client()
        client._http.get = AsyncMock(
            return_value=_mock_response(status_code=403, json_data={"message": "forbidden"})
        )
        with pytest.raises(AlpacaAPIError) as exc_info:
            await client.get_latest_quote("AAPL")
        assert exc_info.value.status_code == 403

    @patch("printer.support.retry.asyncio.sleep", new_callable=AsyncMock)
    async def test_5xx_response_raises_alpaca_error(self, _sleep: AsyncMock) -> None:
        from printer.brokers.alpaca.client import AlpacaAPIError

        client = _make_market_data_client()
        client._http.get = AsyncMock(
            return_value=_mock_response(status_code=500, json_data={"message": "internal error"})
        )
        with pytest.raises(AlpacaAPIError) as exc_info:
            await client.get_latest_quote("AAPL")
        assert exc_info.value.status_code == 500


class TestGetBarsPagination:
    async def test_follows_next_page_token(self) -> None:
        client = _make_market_data_client()
        # Mock data in descending order (as Alpaca returns with sort=desc)
        page1 = _mock_response(
            json_data={
                "bars": {"AAPL": [_mock_bar_data(c=102.0)]},
                "next_page_token": "tok1",
            }
        )
        page2 = _mock_response(
            json_data={
                "bars": {"AAPL": [_mock_bar_data(c=101.0), _mock_bar_data(c=100.0)]},
            }
        )
        client._http.get = AsyncMock(side_effect=[page1, page2])
        bars = await client.get_bars("AAPL", limit=30)
        assert len(bars) == 3
        # After reversal: ascending order
        assert bars[0].close == Decimal("100.0")
        assert bars[2].close == Decimal("102.0")
        assert client._http.get.call_count == 2

    async def test_respects_limit_via_max_items(self) -> None:
        client = _make_market_data_client()
        # Mock data in descending order (as Alpaca returns with sort=desc)
        page1 = _mock_response(
            json_data={
                "bars": {"AAPL": [_mock_bar_data(c=101.0), _mock_bar_data(c=100.0)]},
                "next_page_token": "tok1",
            }
        )
        client._http.get = AsyncMock(side_effect=[page1])
        bars = await client.get_bars("AAPL", limit=2)
        assert len(bars) == 2
        # max_items=2 stops pagination after first page (no second fetch)
        assert client._http.get.call_count == 1
        # After reversal: ascending order
        assert bars[0].close == Decimal("100.0")
        assert bars[1].close == Decimal("101.0")


class TestGetBarsStartEnd:
    """Test get_bars with start and end datetime parameters."""

    async def test_start_and_end_passed_to_params(self) -> None:
        client = _make_market_data_client()
        start = datetime(2024, 1, 1, tzinfo=UTC)
        end = datetime(2024, 6, 1, tzinfo=UTC)
        page = _mock_response(json_data={"bars": {"AAPL": [_mock_bar_data(c=150.0)]}})
        client._http.get = AsyncMock(return_value=page)
        bars = await client.get_bars("AAPL", start=start, end=end, limit=5)
        assert len(bars) == 1
        # Verify start and end are in the request params
        params = _sent_params(client._http.get)
        assert params["start"] == start.isoformat()
        assert params["end"] == end.isoformat()


class TestGetBarsFeedSelection:
    """Test SIP-first with IEX fallback for stock bars."""

    async def test_defaults_to_sip_when_not_blocked(self) -> None:
        """When SIP hasn't been blocked, no feed param is set (defaults to SIP)."""
        client = _make_market_data_client()
        page = _mock_response(json_data={"bars": {"AAPL": [_mock_bar_data(c=150.0)]}})
        client._http.get = AsyncMock(return_value=page)
        await client.get_bars("AAPL", timeframe="5Min", limit=10)
        assert "feed" not in _sent_params(client._http.get)

    async def test_old_end_uses_sip(self) -> None:
        """Historical queries (old end) use SIP even when blocked."""
        client = _make_market_data_client()
        client._sip_blocked = True
        page = _mock_response(json_data={"bars": {"AAPL": [_mock_bar_data(c=150.0)]}})
        client._http.get = AsyncMock(return_value=page)
        old_end = datetime(2024, 1, 1, tzinfo=UTC)
        await client.get_bars("AAPL", timeframe="5Min", end=old_end, limit=10)
        assert "feed" not in _sent_params(client._http.get)

    async def test_sip_403_falls_back_to_iex(self) -> None:
        """A SIP 403 triggers IEX fallback and sets _sip_blocked."""
        client = _make_market_data_client()
        sip_error = _mock_response(
            status_code=403,
            json_data={"message": "subscription does not permit querying recent SIP data"},
        )
        good_page = _mock_response(json_data={"bars": {"AAPL": [_mock_bar_data(c=150.0)]}})
        client._http.get = AsyncMock(side_effect=[sip_error, good_page])
        bars = await client.get_bars("AAPL", timeframe="1Hour", limit=10)
        assert len(bars) == 1
        assert client._sip_blocked is True
        # Second call used IEX
        assert _sent_params(client._http.get, -1)["feed"] == "iex"

    async def test_sip_blocked_skips_sip_for_recent_end(self) -> None:
        """Once blocked, recent queries go straight to IEX."""
        client = _make_market_data_client()
        client._sip_blocked = True
        page = _mock_response(json_data={"bars": {"AAPL": [_mock_bar_data(c=150.0)]}})
        client._http.get = AsyncMock(return_value=page)
        await client.get_bars("AAPL", timeframe="1Day", limit=30)
        assert _sent_params(client._http.get)["feed"] == "iex"

    async def test_non_sip_403_still_raises(self) -> None:
        """A 403 that isn't about SIP is not caught."""
        from printer.brokers.alpaca.client import AlpacaAPIError

        client = _make_market_data_client()
        client._http.get = AsyncMock(
            return_value=_mock_response(status_code=403, json_data={"message": "forbidden"})
        )
        with pytest.raises(AlpacaAPIError) as exc_info:
            await client.get_bars("AAPL", timeframe="1Hour", limit=10)
        assert exc_info.value.status_code == 403


class TestGetMultiBarsIntraday:
    """Intraday multi-symbol bars: one newest-first fetch per symbol."""

    async def test_one_desc_request_per_symbol_in_chronological_order(self) -> None:
        client = _make_market_data_client()
        newest_first = {
            "AAPL": [_mock_bar_data(c=2.0), _mock_bar_data(c=1.0)],
            "MSFT": [_mock_bar_data(c=12.0), _mock_bar_data(c=11.0)],
        }

        async def get(path: str, params: dict[str, Any]) -> Any:
            symbol = params["symbols"]
            bars = {symbol: newest_first[symbol]} if symbol in newest_first else {}
            return _mock_response(json_data={"bars": bars})

        client._http.get = AsyncMock(side_effect=get)
        start = datetime(2026, 9, 1, tzinfo=UTC)

        result = await client.get_multi_bars(
            ["AAPL", "MSFT", "NOPE"], timeframe="5Min", start=start, limit=2
        )

        assert {s: [b.close for b in bars] for s, bars in result.items()} == {
            "AAPL": [Decimal("1.0"), Decimal("2.0")],
            "MSFT": [Decimal("11.0"), Decimal("12.0")],
        }
        sent = [_sent_params(client._http.get, i) for i in range(3)]
        assert sorted(p["symbols"] for p in sent) == ["AAPL", "MSFT", "NOPE"]
        for params in sent:
            assert params["sort"] == "desc"
            assert params["limit"] == 2
            assert params["timeframe"] == "5Min"
            assert params["start"] == start.isoformat()

    async def test_bounds_symbols_in_flight(self) -> None:
        client = _make_market_data_client()
        in_flight = peak = 0

        async def get(path: str, params: dict[str, Any]) -> Any:
            nonlocal in_flight, peak
            in_flight += 1
            peak = max(peak, in_flight)
            await asyncio.sleep(0.01)
            in_flight -= 1
            return _mock_response(json_data={"bars": {params["symbols"]: [_mock_bar_data()]}})

        client._http.get = AsyncMock(side_effect=get)

        result = await client.get_multi_bars([f"S{i}" for i in range(25)], "1Hour", limit=1)

        assert len(result) == 25
        assert peak == 10

    async def test_failed_symbol_cancels_the_others(self) -> None:
        client = _make_market_data_client()
        cancelled = asyncio.Event()

        async def get(path: str, params: dict[str, Any]) -> Any:
            if params["symbols"] == "S0":
                return _mock_response(status_code=400, json_data={"message": "invalid symbol: S0"})
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.set()
                raise

        client._http.get = AsyncMock(side_effect=get)

        with pytest.raises(AlpacaAPIError, match="invalid symbol"):
            await client.get_multi_bars([f"S{i}" for i in range(12)], "1Min", limit=1)
        assert cancelled.is_set()


class TestGetMultiBars:
    """Daily-and-longer multi-symbol bars: one ascending window fetch, grouped by
    symbol, tail-trimmed."""

    async def test_fetches_symbol_groups_separately_and_merges(self) -> None:
        client = _make_market_data_client()
        symbols = [f"S{i}" for i in range(12)]

        async def get(path: str, params: dict[str, Any]) -> Any:
            requested = params["symbols"].split(",")
            return _mock_response(json_data={"bars": {s: [_mock_bar_data()] for s in requested}})

        client._http.get = AsyncMock(side_effect=get)

        result = await client.get_multi_bars(symbols, "1Day", limit=1)

        assert sorted(result) == sorted(symbols)
        sent = {_sent_params(client._http.get, i)["symbols"] for i in range(2)}
        assert sent == {",".join(symbols[:10]), ",".join(symbols[10:])}

    async def test_failed_group_cancels_the_others(self) -> None:
        client = _make_market_data_client()
        cancelled = asyncio.Event()

        async def get(path: str, params: dict[str, Any]) -> Any:
            if params["symbols"].startswith("S0,"):
                return _mock_response(status_code=400, json_data={"message": "invalid symbol: S0"})
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.set()
                raise

        client._http.get = AsyncMock(side_effect=get)

        with pytest.raises(AlpacaAPIError, match="invalid symbol"):
            await client.get_multi_bars([f"S{i}" for i in range(12)], "1Day", limit=1)
        assert cancelled.is_set()

    async def test_merges_symbol_across_pages_and_keeps_newest(self) -> None:
        client = _make_market_data_client()
        page1 = _mock_response(
            json_data={
                "bars": {
                    "AAPL": [_mock_bar_data(c=1.0), _mock_bar_data(c=2.0)],
                    "MSFT": [_mock_bar_data(c=10.0)],
                },
                "next_page_token": "tok1",
            }
        )
        # Alpaca continues MSFT on the next page.
        page2 = _mock_response(
            json_data={"bars": {"MSFT": [_mock_bar_data(c=11.0), _mock_bar_data(c=12.0)]}}
        )
        client._http.get = AsyncMock(side_effect=[page1, page2])
        start = datetime(2026, 9, 1, tzinfo=UTC)

        result = await client.get_multi_bars(["AAPL", "MSFT", "NOPE"], "1Day", start=start, limit=2)

        assert {s: [b.close for b in bars] for s, bars in result.items()} == {
            "AAPL": [Decimal("1.0"), Decimal("2.0")],
            "MSFT": [Decimal("11.0"), Decimal("12.0")],
        }
        assert all(b.symbol == "MSFT" for b in result["MSFT"])
        first = _sent_params(client._http.get, 0)
        assert "page_token" not in first
        assert first["symbols"] == "AAPL,MSFT,NOPE"
        assert first["limit"] == 10_000  # per page across symbols, not per symbol
        assert "sort" not in first  # ascending, so each symbol's tail is its newest
        assert first["adjustment"] == "split"
        assert first["start"] == start.isoformat()
        assert _sent_params(client._http.get, 1)["page_token"] == "tok1"

    @patch("printer.support.retry.asyncio.sleep", new_callable=AsyncMock)
    async def test_transient_error_mid_paging_retries_that_page(self, _sleep: AsyncMock) -> None:
        client = _make_market_data_client()
        page1 = _mock_response(
            json_data={"bars": {"AAPL": [_mock_bar_data(c=1.0)]}, "next_page_token": "tok1"}
        )
        unavailable = _mock_response(status_code=503, json_data={"message": "unavailable"})
        page2 = _mock_response(json_data={"bars": {"AAPL": [_mock_bar_data(c=2.0)]}})
        client._http.get = AsyncMock(side_effect=[page1, unavailable, page2])

        result = await client.get_multi_bars(["AAPL"], "1Week", limit=5)

        assert [b.close for b in result["AAPL"]] == [Decimal("1.0"), Decimal("2.0")]
        assert _sent_params(client._http.get, 1)["page_token"] == "tok1"
        assert _sent_params(client._http.get, 2)["page_token"] == "tok1"

    async def test_sip_403_falls_back_to_iex(self) -> None:
        client = _make_market_data_client()
        sip_error = _mock_response(
            status_code=403,
            json_data={"message": "subscription does not permit querying recent SIP data"},
        )
        good_page = _mock_response(json_data={"bars": {"AAPL": [_mock_bar_data(c=150.0)]}})
        client._http.get = AsyncMock(side_effect=[sip_error, good_page])

        result = await client.get_multi_bars(["AAPL"], timeframe="1Day", limit=10)

        assert len(result["AAPL"]) == 1
        assert client._sip_blocked is True
        assert _sent_params(client._http.get)["feed"] == "iex"


class TestGetSnapshots:
    """Test get_snapshots for multiple symbols and crypto wrapping."""

    async def test_get_snapshots_multiple_symbols(self) -> None:
        client = _make_market_data_client()
        snap_data = {
            "AAPL": {
                "latestTrade": {"p": 150.0, "s": 100, "t": _NOW},
                "latestQuote": {"bp": 149.0, "ap": 151.0, "bs": 200, "as": 100},
            },
            "GOOG": {
                "latestTrade": {"p": 175.0, "s": 50, "t": _NOW},
                "latestQuote": {"bp": 174.0, "ap": 176.0, "bs": 300, "as": 150},
            },
        }
        client._get = AsyncMock(return_value=snap_data)
        results = await client.get_snapshots(["AAPL", "GOOG"])
        assert len(results) == 2
        symbols = {r.symbol for r in results}
        assert symbols == {"AAPL", "GOOG"}

    async def test_get_snapshots_crypto_wrapped_format(self) -> None:
        """Crypto endpoint wraps results in a 'snapshots' key."""
        client = _make_market_data_client()
        snap_data = {
            "snapshots": {
                "BTC/USD": {
                    "latestTrade": {"p": 60000.0, "s": 1, "t": _NOW},
                    "latestQuote": {"bp": 59900.0, "ap": 60100.0, "bs": 5, "as": 3},
                },
            }
        }
        client._get = AsyncMock(return_value=snap_data)
        results = await client.get_snapshots(["BTC/USD"])
        assert len(results) == 1
        assert results[0].symbol == "BTC/USD"

    async def test_get_snapshots_missing_symbol_logged(self) -> None:
        """Missing symbols are logged and excluded from results."""
        client = _make_market_data_client()
        snap_data = {
            "AAPL": {
                "latestTrade": {"p": 150.0, "s": 100, "t": _NOW},
                "latestQuote": {"bp": 149.0, "ap": 151.0, "bs": 200, "as": 100},
            },
        }
        client._get = AsyncMock(return_value=snap_data)
        results = await client.get_snapshots(["AAPL", "INVALID"])
        assert len(results) == 1
        assert results[0].symbol == "AAPL"


class TestMarketDataClientMethods:
    """Test the high-level client methods (get_news, get_market_movers, get_most_actives)."""

    async def test_get_news_without_symbols(self) -> None:
        client = _make_market_data_client()
        news_data = [
            {
                "id": 1,
                "headline": "Markets rally",
                "source": "Reuters",
                "url": "https://example.com/1",
                "summary": "Everything up",
                "created_at": _NOW,
                "updated_at": _NOW,
                "symbols": ["SPY"],
                "author": "Bob",
            },
        ]
        with patch(
            "printer.brokers.alpaca.data_common.fetch_all_pages",
            new_callable=AsyncMock,
            return_value=news_data,
        ) as mock_fetch:
            result = await client.get_news(limit=5)
            assert len(result) == 1
            assert result[0].headline == "Markets rally"
            # Verify symbols param was NOT set when no symbols passed
            call_params = mock_fetch.call_args[0][2]  # third positional arg = params
            assert "symbols" not in call_params

    async def test_get_news_with_symbols(self) -> None:
        client = _make_market_data_client()
        with patch(
            "printer.brokers.alpaca.data_common.fetch_all_pages",
            new_callable=AsyncMock,
            return_value=[],
        ) as mock_fetch:
            await client.get_news(symbols=["AAPL", "GOOG"], limit=5)
            call_params = mock_fetch.call_args[0][2]
            assert call_params["symbols"] == "AAPL,GOOG"

    async def test_get_news_include_content(self) -> None:
        client = _make_market_data_client()
        with patch(
            "printer.brokers.alpaca.data_common.fetch_all_pages",
            new_callable=AsyncMock,
            return_value=[],
        ) as mock_fetch:
            await client.get_news(limit=5, include_content=True)
            call_params = mock_fetch.call_args[0][2]
            assert call_params["include_content"] == "true"

    async def test_get_news_exclude_content_by_default(self) -> None:
        client = _make_market_data_client()
        with patch(
            "printer.brokers.alpaca.data_common.fetch_all_pages",
            new_callable=AsyncMock,
            return_value=[],
        ) as mock_fetch:
            await client.get_news(limit=5)
            call_params = mock_fetch.call_args[0][2]
            assert call_params["include_content"] == "false"

    async def test_get_news_keeps_contentless_unless_excluded(self) -> None:
        """Headline-only briefs stay in body calls too; only an explicit exclusion drops them."""
        client = _make_market_data_client()
        with patch(
            "printer.brokers.alpaca.data_common.fetch_all_pages",
            new_callable=AsyncMock,
            return_value=[],
        ) as mock_fetch:
            await client.get_news(limit=5)
            assert mock_fetch.call_args[0][2]["exclude_contentless"] == "false"
            await client.get_news(limit=5, include_content=True)
            assert mock_fetch.call_args[0][2]["exclude_contentless"] == "false"
            await client.get_news(limit=5, exclude_contentless=True)
            assert mock_fetch.call_args[0][2]["exclude_contentless"] == "true"

    async def test_get_news_clamps_per_page_to_alpaca_max(self) -> None:
        """Alpaca's news endpoint caps each request at 50 articles. ``get_news``
        must clamp the per-request size while still letting ``fetch_all_pages``
        paginate to the caller's full ``limit``.
        """
        client = _make_market_data_client()
        with patch(
            "printer.brokers.alpaca.data_common.fetch_all_pages",
            new_callable=AsyncMock,
            return_value=[],
        ) as mock_fetch:
            await client.get_news(limit=100)
            call_params = mock_fetch.call_args[0][2]
            # Per-page request size is capped at 50, not the caller's 100.
            assert call_params["limit"] == 50
            # But max_items keeps the caller's intent — total cap is 100.
            assert mock_fetch.call_args.kwargs["max_items"] == 100

    async def test_get_news_below_per_page_max_unchanged(self) -> None:
        client = _make_market_data_client()
        with patch(
            "printer.brokers.alpaca.data_common.fetch_all_pages",
            new_callable=AsyncMock,
            return_value=[],
        ) as mock_fetch:
            await client.get_news(limit=10)
            call_params = mock_fetch.call_args[0][2]
            assert call_params["limit"] == 10
            assert mock_fetch.call_args.kwargs["max_items"] == 10

    async def test_get_market_movers(self) -> None:
        client = _make_market_data_client()
        client._get = AsyncMock(
            return_value={
                "gainers": [
                    {"symbol": "NVDA", "percent_change": 5.2, "change": 3.50, "price": 70.80},
                ],
                "losers": [
                    {"symbol": "INTC", "percent_change": -3.1, "change": -1.20, "price": 37.50},
                ],
            }
        )
        result = await client.get_market_movers(top=5)
        assert len(result["gainers"]) == 1
        assert len(result["losers"]) == 1
        assert result["gainers"][0].symbol == "NVDA"
        assert result["losers"][0].symbol == "INTC"

    async def test_get_most_actives(self) -> None:
        client = _make_market_data_client()
        client._get = AsyncMock(
            return_value={
                "most_actives": [
                    {"symbol": "TSLA", "volume": 50_000_000, "trade_count": 1_200_000},
                ],
            }
        )
        result = await client.get_most_actives(top=5)
        assert len(result) == 1
        assert result[0].symbol == "TSLA"
        assert result[0].volume == Decimal("50000000")


class TestMarketDataClientRetry:
    @patch("printer.support.retry.asyncio.sleep", new_callable=AsyncMock)
    async def test_retries_transient_then_succeeds(self, _sleep: AsyncMock) -> None:
        """A transient ConnectionError on the first call recovers on the second."""
        client = _make_market_data_client()
        good_response = _mock_response(
            json_data={"quotes": {"AAPL": {"bp": 150, "ap": 151, "bs": 100, "as": 50, "t": _NOW}}}
        )
        client._http.get = AsyncMock(side_effect=[ConnectionError("reset"), good_response])
        quote = await client.get_latest_quote("AAPL")
        assert quote.symbol == "AAPL"
        assert client._http.get.call_count == 2

    @patch("printer.support.retry.asyncio.sleep", new_callable=AsyncMock)
    async def test_retries_429_then_succeeds(self, _sleep: AsyncMock) -> None:
        """A 429 rate-limit response retries and recovers."""
        from printer.brokers.alpaca.client import AlpacaAPIError

        client = _make_market_data_client()
        good_response = _mock_response(
            json_data={"quotes": {"AAPL": {"bp": 150, "ap": 151, "bs": 100, "as": 50, "t": _NOW}}}
        )
        client._http.get = AsyncMock(
            side_effect=[AlpacaAPIError(429, "rate limited"), good_response]
        )
        quote = await client.get_latest_quote("AAPL")
        assert quote.symbol == "AAPL"


class TestGetNewsStartEnd:
    """Tests for get_news start/end time range parameters."""

    async def test_start_end_passed_to_params(self) -> None:
        from printer.brokers.alpaca.market_data import MarketDataClient

        settings = make_settings()
        client = MarketDataClient(settings)
        start = datetime(2026, 3, 17, 10, 0, 0, tzinfo=UTC)
        end = datetime(2026, 3, 17, 16, 0, 0, tzinfo=UTC)

        client._http.get = AsyncMock(return_value=_mock_response(json_data={"news": []}))
        await client.get_news(symbols=["AAPL"], start=start, end=end)
        await client.close()

        params = _sent_params(client._http.get)
        assert "start" in params
        assert "end" in params
        assert params["start"] == start.isoformat()
        assert params["end"] == end.isoformat()

    async def test_start_end_omitted_when_none(self) -> None:
        from printer.brokers.alpaca.market_data import MarketDataClient

        settings = make_settings()
        client = MarketDataClient(settings)

        client._http.get = AsyncMock(return_value=_mock_response(json_data={"news": []}))
        await client.get_news(symbols=["AAPL"])
        await client.close()

        params = _sent_params(client._http.get)
        assert "start" not in params
        assert "end" not in params


class TestOvernightFeedSelection:
    """Overnight (8pm-4am ET) feed selection + boats->overnight->default fallback."""

    async def test_quote_uses_boats_in_overnight_window(self) -> None:
        client = _make_md_client_at(_OVERNIGHT_NOW)
        page = _mock_response(json_data={"quotes": {"AAPL": _mock_quote_data()}})
        client._http.get = AsyncMock(return_value=page)
        await client.get_latest_quote("AAPL")
        assert _sent_params(client._http.get)["feed"] == "boats"

    async def test_quote_uses_default_feed_in_daytime(self) -> None:
        client = _make_md_client_at(_DAYTIME_NOW)
        page = _mock_response(json_data={"quotes": {"AAPL": _mock_quote_data()}})
        client._http.get = AsyncMock(return_value=page)
        await client.get_latest_quote("AAPL")
        assert "feed" not in _sent_params(client._http.get)

    async def test_snapshot_never_uses_overnight_feed(self) -> None:
        # Snapshots feed position marks; the overnight feed returns days-stale trades
        # for names that don't trade overnight, so snapshots stay on the default feed.
        client = _make_md_client_at(_OVERNIGHT_NOW)
        snap = {"AAPL": {"latestTrade": {"p": 150.0, "s": 100, "t": _NOW}}}
        client._http.get = AsyncMock(return_value=_mock_response(json_data=snap))
        await client.get_snapshot("AAPL")
        assert "feed" not in _sent_params(client._http.get)

    async def test_bars_never_use_overnight_feed(self) -> None:
        # Bars are history/technicals — the overnight feed only carries the overnight
        # tape (daily bars become the overnight aggregate, regular ranges come back
        # empty), so bars stay on the default SIP feed even during the overnight window.
        client = _make_md_client_at(_OVERNIGHT_NOW)
        page = _mock_response(json_data={"bars": {"AAPL": [_mock_bar_data(c=150.0)]}})
        client._http.get = AsyncMock(return_value=page)
        await client.get_bars("AAPL", timeframe="1Min", limit=5)
        assert "feed" not in _sent_params(client._http.get)

    async def test_boats_403_downgrades_to_overnight_and_caches(self) -> None:
        client = _make_md_client_at(_OVERNIGHT_NOW)
        boats_403 = _mock_response(
            status_code=403, json_data={"message": "subscription does not permit boats"}
        )
        good = _mock_response(json_data={"quotes": {"AAPL": _mock_quote_data()}})
        client._http.get = AsyncMock(side_effect=[boats_403, good, good])
        await client.get_latest_quote("AAPL")
        assert _sent_params(client._http.get, 0)["feed"] == "boats"
        assert _sent_params(client._http.get, 1)["feed"] == "overnight"
        # Resolution is cached: the next call goes straight to the overnight feed.
        await client.get_latest_quote("AAPL")
        assert _sent_params(client._http.get, -1)["feed"] == "overnight"
        assert client._overnight_feed == "overnight"

    async def test_both_overnight_feeds_403_fall_back_to_default(self) -> None:
        client = _make_md_client_at(_OVERNIGHT_NOW)
        forbidden = {"message": "subscription does not permit"}
        good = _mock_response(json_data={"quotes": {"AAPL": _mock_quote_data()}})
        client._http.get = AsyncMock(
            side_effect=[
                _mock_response(status_code=403, json_data=forbidden),
                _mock_response(status_code=403, json_data=forbidden),
                good,
            ]
        )
        await client.get_latest_quote("AAPL")
        assert "feed" not in _sent_params(client._http.get, -1)
        assert client._overnight_feed is None

    async def test_exhausted_feed_reprobes_next_session_not_at_midnight(self) -> None:
        # A 403 chain that exhausts the feed must not disable overnight data for the
        # client's whole lifetime — but it must NOT re-probe again at midnight within
        # the same session (which spans midnight); only the next session re-probes.
        from printer.brokers.alpaca.market_data import MarketDataClient

        clock = {"now": datetime(2026, 6, 24, 22, 0, tzinfo=_ET)}  # session opens this evening
        with patch("printer.brokers.alpaca.data_common.httpx.AsyncClient"):
            client = MarketDataClient(make_settings(), now_fn=lambda: clock["now"])
        forbidden = {"message": "subscription does not permit"}
        good = _mock_response(json_data={"quotes": {"AAPL": _mock_quote_data()}})
        client._http.get = AsyncMock(
            side_effect=[
                _mock_response(status_code=403, json_data=forbidden),  # boats
                _mock_response(status_code=403, json_data=forbidden),  # overnight
                good,  # account default
            ]
        )
        await client.get_latest_quote("AAPL")
        assert client._overnight_feed is None  # exhausted for this session

        # Same session, after midnight ET -> no re-probe, still the account default.
        clock["now"] = datetime(2026, 6, 25, 2, 0, tzinfo=_ET)
        client._http.get = AsyncMock(return_value=good)
        await client.get_latest_quote("AAPL")
        assert "feed" not in _sent_params(client._http.get)

        # Next overnight session (next evening) -> re-probe from the primary feed.
        clock["now"] = datetime(2026, 6, 25, 22, 0, tzinfo=_ET)
        client._http.get = AsyncMock(return_value=good)
        await client.get_latest_quote("AAPL")
        assert _sent_params(client._http.get)["feed"] == "boats"

    async def test_crypto_client_never_selects_overnight_feed(self) -> None:
        from printer.brokers.alpaca.crypto_market_data import CryptoMarketDataClient

        with patch("printer.brokers.alpaca.data_common.httpx.AsyncClient"):
            client = CryptoMarketDataClient(make_settings())
        # Crypto inherits the base hook -> no feed param, even during overnight hours.
        assert client._stock_feed() is None

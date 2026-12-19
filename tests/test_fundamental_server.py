"""Tests for FMP MCP tool definitions."""

from __future__ import annotations

from datetime import UTC, date, datetime
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from fastmcp.exceptions import ToolError

from printer.mcp.responses import PAGE_BUDGET_CHARS
from printer.mcp.tools.research.fundamental import (
    get_company_profile,
    get_congressional_trades,
    get_earnings_calendar,
    get_economic_calendar,
    get_income_statement,
    get_insider_trades,
    get_latest_insider_trades,
    screen_stocks,
)
from printer.tracking.store import TrackingStore
from printer.trading.fundamental_client import FmpAPIError, FmpClient
from printer.trading.fundamentals import (
    CompanyProfile,
    CongressionalTrade,
    EarningsEvent,
    EconomicEvent,
    IncomeStatement,
    InsiderTrade,
    ScreenerResult,
    _to_int,
    _to_opt_int,
)
from tests.helpers import (
    frozen_datetime,
    make_base_state_kwargs,
    make_ctx,
    make_fmp_settings,
    mock_fmp_client,
)


class TestToInt:
    """FMP returns volume fields as string-floats; coercion must not crash."""

    def test_string_float_does_not_crash(self) -> None:
        assert _to_int("1234.0") == 1234
        assert _to_opt_int("99.0") == 99

    def test_plain_and_numeric_values(self) -> None:
        assert _to_int("1234") == 1234
        assert _to_int(1234.0) == 1234
        assert _to_int(7) == 7

    def test_empty_and_none(self) -> None:
        assert _to_int(None) == 0
        assert _to_int("") == 0
        assert _to_opt_int(None) is None
        assert _to_opt_int("") is None


async def _make_fmp_ctx(
    tracking_store: TrackingStore,
    fmp: AsyncMock | None = None,
) -> tuple[object, AsyncMock]:
    """Build a mock context with FMP client for testing fundamental tools."""
    base = await make_base_state_kwargs(tracking_store)
    client = fmp or mock_fmp_client()
    state = SimpleNamespace(**base, fmp_client=client)
    return make_ctx(state), client


class TestGetCompanyProfile:
    @pytest.mark.anyio
    async def test_returns_profile(self, tracking_store: TrackingStore) -> None:
        ctx, fmp = await _make_fmp_ctx(tracking_store)
        fmp.get_company_profile.return_value = CompanyProfile.model_validate(
            {
                "symbol": "AAPL",
                "companyName": "Apple Inc.",
                "price": 175.43,
                "marketCap": 2750000000000,
                "sector": "Technology",
                "industry": "Consumer Electronics",
                "beta": 1.29,
                "averageVolume": 58764321,
                "changePercentage": 0.55,
                "description": "Apple designs electronics.",
                "isEtf": False,
                "isActivelyTrading": True,
            }
        )

        result = await get_company_profile(symbol="AAPL", ctx=ctx)

        assert isinstance(result, CompanyProfile)
        assert result.symbol == "AAPL"
        assert result.company_name == "Apple Inc."
        assert result.market_cap == Decimal("2750000000000")
        assert result.sector == "Technology"
        assert result.beta == Decimal("1.29")
        fmp.get_company_profile.assert_awaited_once_with("AAPL")

    @pytest.mark.anyio
    async def test_uppercases_symbol(self, tracking_store: TrackingStore) -> None:
        ctx, fmp = await _make_fmp_ctx(tracking_store)
        fmp.get_company_profile.return_value = CompanyProfile.model_validate(
            {"symbol": "AAPL", "price": 175}
        )

        await get_company_profile(symbol="aapl", ctx=ctx)
        fmp.get_company_profile.assert_awaited_once_with("AAPL")


class TestGetEarningsCalendar:
    @pytest.mark.anyio
    async def test_returns_events(self, tracking_store: TrackingStore) -> None:
        ctx, fmp = await _make_fmp_ctx(tracking_store)
        fmp.get_earnings_calendar.return_value = [
            EarningsEvent.model_validate(
                {
                    "date": "2026-03-20",
                    "symbol": "AAPL",
                    "epsEstimated": 1.62,
                    "revenueEstimated": 94200000000,
                    "lastUpdated": "2026-03-17",
                }
            ),
            EarningsEvent.model_validate(
                {
                    "date": "2026-03-21",
                    "symbol": "MSFT",
                    "epsEstimated": 3.10,
                }
            ),
        ]

        result = await get_earnings_calendar(ctx=ctx)

        assert result.total == 2
        assert result.offset == 0
        assert result.has_more is False
        assert len(result.events) == 2
        assert all(isinstance(e, EarningsEvent) for e in result.events)
        assert result.events[0].symbol == "AAPL"
        assert result.events[0].eps_estimated == Decimal("1.62")

    @pytest.mark.anyio
    async def test_default_window_is_seven_days_from_the_market_date(
        self, tracking_store: TrackingStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """At 10pm ET the UTC date is already tomorrow; tonight's reporters
        still belong to today's window."""
        evening = datetime(2026, 12, 12, 3, 0, tzinfo=UTC)  # Dec 11, 22:00 ET
        monkeypatch.setattr(
            "printer.mcp.tools.research.fundamental.datetime", frozen_datetime(evening)
        )
        ctx, fmp = await _make_fmp_ctx(tracking_store)
        fmp.get_earnings_calendar.return_value = []

        await get_earnings_calendar(ctx=ctx)

        fmp.get_earnings_calendar.assert_awaited_once_with(
            from_date=date(2026, 12, 11), to_date=date(2026, 12, 18)
        )

    @pytest.mark.anyio
    async def test_symbol_uses_per_ticker_endpoint_and_filters_window(
        self, tracking_store: TrackingStore
    ) -> None:
        """When symbol is passed, hit the per-ticker endpoint and filter to the date window."""
        ctx, fmp = await _make_fmp_ctx(tracking_store)
        fmp.get_earnings_for_symbol.return_value = [
            EarningsEvent.model_validate({"date": "2026-04-21", "symbol": "UNH"}),
            EarningsEvent.model_validate({"date": "2026-01-27", "symbol": "UNH"}),
            EarningsEvent.model_validate({"date": "2025-10-28", "symbol": "UNH"}),
        ]

        result = await get_earnings_calendar(
            from_date="2026-01-01", to_date="2026-12-31", symbol="unh", ctx=ctx
        )

        assert [e.date for e in result.events] == ["2026-01-27", "2026-04-21"]
        assert result.total == 2
        assert result.has_more is False
        fmp.get_earnings_for_symbol.assert_awaited_once_with("UNH")
        fmp.get_earnings_calendar.assert_not_awaited()

    @pytest.mark.anyio
    async def test_comma_list_returns_every_tickers_events(
        self, tracking_store: TrackingStore
    ) -> None:
        ctx, fmp = await _make_fmp_ctx(tracking_store)
        reports = {
            "LLY": [
                EarningsEvent.model_validate({"date": "2027-02-03", "symbol": "LLY"}),
                EarningsEvent.model_validate({"date": "2026-10-30", "symbol": "LLY"}),
            ],
            "NEE": [EarningsEvent.model_validate({"date": "2027-01-27", "symbol": "NEE"})],
        }
        fmp.get_earnings_for_symbol.side_effect = lambda ticker: reports[ticker]

        result = await get_earnings_calendar(
            from_date="2026-12-01", to_date="2027-03-15", symbol="lly, NEE,LLY", ctx=ctx
        )

        assert [(e.symbol, e.date) for e in result.events] == [
            ("NEE", "2027-01-27"),
            ("LLY", "2027-02-03"),
        ]
        assert result.total == 2
        assert sorted(c.args for c in fmp.get_earnings_for_symbol.await_args_list) == [
            ("LLY",),
            ("NEE",),
        ]

    @pytest.mark.anyio
    async def test_comma_list_names_the_ticker_fmp_refused(
        self, tracking_store: TrackingStore
    ) -> None:
        ctx, fmp = await _make_fmp_ctx(tracking_store)

        async def report(ticker: str) -> list[EarningsEvent]:
            if ticker == "BF.B":
                raise FmpAPIError(402, "Premium Query Parameter: 'Special Endpoint'")
            return []

        fmp.get_earnings_for_symbol.side_effect = report

        with pytest.raises(ToolError, match=r"^BF\.B: FMP API error 402: Premium Query"):
            await get_earnings_calendar(symbol="LLY,BF.B", ctx=ctx)

    @pytest.mark.anyio
    async def test_comma_list_over_the_cap_is_refused(self, tracking_store: TrackingStore) -> None:
        ctx, fmp = await _make_fmp_ctx(tracking_store)
        symbols = ",".join(f"T{i}" for i in range(51))

        with pytest.raises(ToolError, match="51 symbols requested — send at most 50 per call"):
            await get_earnings_calendar(symbol=symbols, ctx=ctx)
        fmp.get_earnings_for_symbol.assert_not_awaited()

    @pytest.mark.anyio
    async def test_custom_dates(self, tracking_store: TrackingStore) -> None:
        ctx, fmp = await _make_fmp_ctx(tracking_store)
        fmp.get_earnings_calendar.return_value = []

        await get_earnings_calendar(from_date="2026-04-01", to_date="2026-04-30", ctx=ctx)
        fmp.get_earnings_calendar.assert_awaited_once_with(
            from_date=date(2026, 4, 1), to_date=date(2026, 4, 30)
        )

    @pytest.mark.anyio
    async def test_malformed_date_names_the_format(self, tracking_store: TrackingStore) -> None:
        ctx, _ = await _make_fmp_ctx(tracking_store)
        with pytest.raises(ToolError, match="Invalid to_date '04/30/2026': must be YYYY-MM-DD"):
            await get_earnings_calendar(to_date="04/30/2026", ctx=ctx)

    @pytest.mark.anyio
    async def test_pages_results_when_over_limit(self, tracking_store: TrackingStore) -> None:
        ctx, fmp = await _make_fmp_ctx(tracking_store)
        fmp.get_earnings_calendar.return_value = [
            EarningsEvent.model_validate({"date": f"2026-03-{(i % 28) + 1:02d}", "symbol": f"S{i}"})
            for i in range(250)
        ]

        first = await get_earnings_calendar(ctx=ctx)
        assert first.total == 250
        assert first.offset == 0
        assert first.has_more is True
        assert len(first.events) == 100

        second = await get_earnings_calendar(ctx=ctx, offset=100)
        assert second.total == 250
        assert second.offset == 100
        assert second.has_more is True
        assert len(second.events) == 100

        third = await get_earnings_calendar(ctx=ctx, offset=200)
        assert third.total == 250
        assert third.offset == 200
        assert third.has_more is False
        assert len(third.events) == 50

    @pytest.mark.anyio
    async def test_pages_stay_within_size_budget(self, tracking_store: TrackingStore) -> None:
        """A full 500-event page is cut to the size budget, and continuing from
        offset + len(events) walks every event exactly once."""
        ctx, fmp = await _make_fmp_ctx(tracking_store)
        fmp.get_earnings_calendar.return_value = [
            EarningsEvent.model_validate(
                {
                    "date": f"2026-03-{(i % 28) + 1:02d}",
                    "symbol": f"S{i:03d}",
                    "epsEstimated": 1.62,
                    "revenueEstimated": 94200000000,
                    "lastUpdated": "2026-03-17",
                }
            )
            for i in range(500)
        ]

        seen: list[str] = []
        has_more = True
        while has_more:
            page = await get_earnings_calendar(ctx=ctx, limit=500, offset=len(seen))
            assert (page.total, page.offset) == (500, len(seen))
            assert sum(len(e.model_dump_json()) for e in page.events) <= PAGE_BUDGET_CHARS
            seen += [e.symbol for e in page.events]
            has_more = page.has_more

        assert sorted(seen) == [f"S{i:03d}" for i in range(500)]


def _econ_event(
    date: str = "2026-04-15",
    event: str = "CPI",
    country: str = "US",
    impact: str = "High",
    **kwargs: object,
) -> EconomicEvent:
    return EconomicEvent.model_validate(
        {"date": date, "event": event, "country": country, "impact": impact, **kwargs}
    )


# Fixed date range that brackets the default _econ_event date (2026-04-15)
_FROM = "2026-04-10"
_TO = "2026-04-20"


class TestGetEconomicCalendar:
    @pytest.mark.anyio
    async def test_returns_events(self, tracking_store: TrackingStore) -> None:
        ctx, fmp = await _make_fmp_ctx(tracking_store)
        fmp.get_economic_calendar.return_value = [
            _econ_event(estimate=3.1, previous=3.0),
        ]

        result = await get_economic_calendar(from_date=_FROM, to_date=_TO, ctx=ctx)

        assert len(result.events) == 1
        assert result.total == 1
        assert result.truncated is False
        assert isinstance(result.events[0], EconomicEvent)
        assert result.events[0].event == "CPI"
        assert result.events[0].impact == "High"
        assert result.events[0].estimate == Decimal("3.1")

    @pytest.mark.anyio
    async def test_an_upcoming_event_has_no_actual_yet(
        self, tracking_store: TrackingStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """FMP carries an earlier print on some upcoming rows; nothing is released early."""
        monkeypatch.setattr(
            "printer.mcp.tools.research.fundamental.datetime",
            frozen_datetime(datetime(2026, 9, 29, 17, 36, tzinfo=UTC)),
        )
        ctx, fmp = await _make_fmp_ctx(tracking_store)
        fmp.get_economic_calendar.return_value = [
            _econ_event(date="2026-09-25 14:20:00", event="GDPNow", actual=5, estimate=5.1),
            _econ_event(
                date="2026-09-30 12:30:00",
                event="GDP Growth Rate QoQ (Q2)",
                actual=1.5,
                estimate=1.5,
                previous=2.1,
                change=-0.6,
                changePercentage=-28.57,
            ),
        ]

        result = await get_economic_calendar(from_date="2026-09-25", to_date="2026-09-30", ctx=ctx)

        released, upcoming = result.events
        assert released.actual == Decimal("5")
        assert (upcoming.actual, upcoming.change, upcoming.change_percentage) == (None, None, None)
        assert (upcoming.estimate, upcoming.previous) == (Decimal("1.5"), Decimal("2.1"))

    @pytest.mark.anyio
    async def test_filters_by_country_default(self, tracking_store: TrackingStore) -> None:
        """Default country filter keeps US/EU/UK/JP/CN, drops others."""
        ctx, fmp = await _make_fmp_ctx(tracking_store)
        fmp.get_economic_calendar.return_value = [
            _econ_event(country="US", event="NFP"),
            _econ_event(country="EU", event="ECB Rate"),
            _econ_event(country="BR", event="Selic Rate"),
            _econ_event(country="PE", event="Peru CPI"),
        ]

        result = await get_economic_calendar(from_date=_FROM, to_date=_TO, ctx=ctx)

        assert len(result.events) == 2
        assert result.total == 2
        assert {e.country for e in result.events} == {"US", "EU"}

    @pytest.mark.anyio
    async def test_country_all_disables_filter(self, tracking_store: TrackingStore) -> None:
        ctx, fmp = await _make_fmp_ctx(tracking_store)
        fmp.get_economic_calendar.return_value = [
            _econ_event(country="US"),
            _econ_event(country="BR"),
            _econ_event(country="PE"),
        ]

        result = await get_economic_calendar(from_date=_FROM, to_date=_TO, country="all", ctx=ctx)

        assert len(result.events) == 3

    @pytest.mark.anyio
    async def test_country_custom(self, tracking_store: TrackingStore) -> None:
        ctx, fmp = await _make_fmp_ctx(tracking_store)
        fmp.get_economic_calendar.return_value = [
            _econ_event(country="US"),
            _econ_event(country="BR"),
            _econ_event(country="JP"),
        ]

        result = await get_economic_calendar(from_date=_FROM, to_date=_TO, country="BR,JP", ctx=ctx)

        assert len(result.events) == 2
        assert {e.country for e in result.events} == {"BR", "JP"}

    @pytest.mark.anyio
    async def test_impact_high(self, tracking_store: TrackingStore) -> None:
        ctx, fmp = await _make_fmp_ctx(tracking_store)
        fmp.get_economic_calendar.return_value = [
            _econ_event(impact="High", event="CPI"),
            _econ_event(impact="Medium", event="Fed Speech"),
            _econ_event(impact="Low", event="Redbook"),
        ]

        result = await get_economic_calendar(from_date=_FROM, to_date=_TO, impact="High", ctx=ctx)

        assert len(result.events) == 1
        assert result.events[0].event == "CPI"

    @pytest.mark.anyio
    async def test_impact_medium_includes_high(self, tracking_store: TrackingStore) -> None:
        ctx, fmp = await _make_fmp_ctx(tracking_store)
        fmp.get_economic_calendar.return_value = [
            _econ_event(impact="High", event="CPI"),
            _econ_event(impact="Medium", event="Fed Speech"),
            _econ_event(impact="Low", event="Redbook"),
        ]

        result = await get_economic_calendar(from_date=_FROM, to_date=_TO, impact="Medium", ctx=ctx)

        assert len(result.events) == 2
        assert {e.event for e in result.events} == {"CPI", "Fed Speech"}

    @pytest.mark.anyio
    async def test_date_filtering(self, tracking_store: TrackingStore) -> None:
        """Events outside the requested date range are excluded."""
        ctx, fmp = await _make_fmp_ctx(tracking_store)
        fmp.get_economic_calendar.return_value = [
            _econ_event(date="2026-04-10", event="In range"),
            _econ_event(date="2026-01-15", event="Historical junk"),
            _econ_event(date="2026-04-20", event="Also in range"),
        ]

        result = await get_economic_calendar(from_date="2026-04-09", to_date="2026-04-23", ctx=ctx)

        assert len(result.events) == 2
        assert {e.event for e in result.events} == {"In range", "Also in range"}

    @pytest.mark.anyio
    async def test_truncates_at_limit(self, tracking_store: TrackingStore) -> None:
        ctx, fmp = await _make_fmp_ctx(tracking_store)
        fmp.get_economic_calendar.return_value = [
            _econ_event(event=f"Event {i}") for i in range(600)
        ]

        result = await get_economic_calendar(from_date=_FROM, to_date=_TO, ctx=ctx)

        assert len(result.events) == 500
        assert result.total == 600
        assert result.truncated is True


class TestScreenStocks:
    @pytest.mark.anyio
    async def test_returns_results(self, tracking_store: TrackingStore) -> None:
        ctx, fmp = await _make_fmp_ctx(tracking_store)
        fmp.get_stock_screener.return_value = [
            ScreenerResult.model_validate(
                {
                    "symbol": "SMCI",
                    "companyName": "Super Micro Computer",
                    "marketCap": 20000000000,
                    "sector": "Technology",
                    "price": 500,
                    "volume": 5000000,
                    "avgVolume": 4200000,
                }
            )
        ]

        result = await screen_stocks(
            market_cap_min=500000000,
            sector="Technology",
            ctx=ctx,
        )

        assert len(result.results) == 1
        assert result.count == 1
        assert isinstance(result.results[0], ScreenerResult)
        assert result.results[0].symbol == "SMCI"
        assert result.results[0].average_volume == 4200000

    @pytest.mark.anyio
    async def test_query_sent_to_fmp(self, tracking_store: TrackingStore) -> None:
        """The exact query each filter set sends, through the real client."""
        sent: list[str] = []

        def fmp_api(request: httpx.Request) -> httpx.Response:
            sent.append(str(request.url.params))
            return httpx.Response(200, json=[])

        client = FmpClient(make_fmp_settings())
        client._http = httpx.AsyncClient(
            base_url="https://fmp.test", transport=httpx.MockTransport(fmp_api)
        )
        ctx, _ = await _make_fmp_ctx(tracking_store, fmp=client)

        await screen_stocks(ctx=ctx)  # still only actively traded, nonzero-volume names
        await screen_stocks(
            market_cap_min=1000,
            market_cap_max=5000,
            sector="Energy",
            industry="Oil & Gas E&P",
            volume_min=100000,
            price_min=Decimal("5.50"),
            price_max=Decimal(50),
            beta_min=0.5,
            beta_max=1.25,
            dividend_min=0.1,
            is_etf=False,
            exchange="NYSE",
            limit=10,
            offset=30,
            ctx=ctx,
        )
        await screen_stocks(volume_min=0, is_etf=True, ctx=ctx)

        assert sent == [
            "apikey=test-fmp-key&limit=21&isActivelyTrading=true&avgVolumeMoreThan=1",
            (
                "apikey=test-fmp-key&limit=41&isActivelyTrading=true&avgVolumeMoreThan=100000"
                "&marketCapMoreThan=1000&marketCapLowerThan=5000&sector=Energy"
                "&industry=Oil+%26+Gas+E%26P&priceMoreThan=5.50&priceLowerThan=50"
                "&betaMoreThan=0.5&betaLowerThan=1.25&dividendMoreThan=0.1&isEtf=false"
                "&exchange=NYSE"
            ),
            "apikey=test-fmp-key&limit=21&isActivelyTrading=true&avgVolumeMoreThan=0&isEtf=true",
        ]

    @pytest.mark.anyio
    async def test_limit_passed_through(self, tracking_store: TrackingStore) -> None:
        """Bounds live in the schema (ge/le) — a valid limit reaches FMP unclamped,
        fetched through the requested page plus one row."""
        ctx, fmp = await _make_fmp_ctx(tracking_store)
        fmp.get_stock_screener.return_value = []

        await screen_stocks(limit=200, offset=50, ctx=ctx)

        assert fmp.get_stock_screener.call_args.kwargs["limit"] == 251

    @pytest.mark.anyio
    async def test_pages_stay_within_budget_and_reach_every_result(
        self, tracking_store: TrackingStore
    ) -> None:
        ctx, fmp = await _make_fmp_ctx(tracking_store)
        rows = [
            ScreenerResult.model_validate(
                {
                    "symbol": f"S{i:03d}",
                    "companyName": f"Company {i} Holdings Incorporated",
                    "marketCap": 10_000_000_000 - i,
                    "sector": "Technology",
                    "industry": "Semiconductors",
                    "price": 123.45,
                    "beta": 1.234,
                    "volume": 5000000,
                    "avgVolume": 4200000,
                    "exchange": "NASDAQ Global Select",
                    "exchangeShortName": "NASDAQ",
                    "country": "US",
                }
            )
            for i in range(250)
        ]
        fmp.get_stock_screener.side_effect = lambda **kwargs: rows[: kwargs["limit"]]

        seen: list[str] = []
        has_more = True
        while has_more:
            page = await screen_stocks(limit=200, offset=len(seen), ctx=ctx)
            assert page.offset == len(seen)
            assert sum(len(r.model_dump_json()) for r in page.results) <= PAGE_BUDGET_CHARS
            seen += [r.symbol for r in page.results]
            has_more = page.has_more

        assert seen == [f"S{i:03d}" for i in range(250)]

    def test_limit_bounds_in_schema(self) -> None:
        """The registration path (Tool.from_function) rejects out-of-range limits."""
        from fastmcp.tools import Tool

        schema = Tool.from_function(screen_stocks).parameters
        limit_schema = schema["properties"]["limit"]
        assert limit_schema["minimum"] == 1
        assert limit_schema["maximum"] == 200


class TestGetIncomeStatement:
    @pytest.mark.anyio
    async def test_returns_statements(self, tracking_store: TrackingStore) -> None:
        ctx, fmp = await _make_fmp_ctx(tracking_store)
        fmp.get_income_statement.return_value = [
            IncomeStatement.model_validate(
                {
                    "date": "2026-03-31",
                    "symbol": "AAPL",
                    "period": "Q1",
                    "fiscalYear": "2026",
                    "revenue": 94200000000,
                    "grossProfit": 44000000000,
                    "operatingIncome": 30000000000,
                    "netIncome": 25000000000,
                    "eps": 1.65,
                    "epsDiluted": 1.62,
                    "ebitda": 35000000000,
                }
            )
        ]

        result = await get_income_statement(symbol="AAPL", ctx=ctx)

        assert len(result.statements) == 1
        assert result.count == 1
        assert isinstance(result.statements[0], IncomeStatement)
        assert result.statements[0].revenue == Decimal("94200000000")
        assert result.statements[0].eps_diluted == Decimal("1.62")
        assert result.statements[0].period == "Q1"


class TestGetInsiderTrades:
    @pytest.mark.anyio
    async def test_returns_trades(self, tracking_store: TrackingStore) -> None:
        ctx, fmp = await _make_fmp_ctx(tracking_store)
        fmp.get_insider_trades.return_value = [
            InsiderTrade.model_validate(
                {
                    "symbol": "AAPL",
                    "transactionDate": "2026-03-15",
                    "reportingCik": "0001663020",
                    "reportingName": "Tim Cook",
                    "transactionType": "S-Sale",
                    "securitiesTransacted": 50000,
                    "securitiesOwned": 3000000,
                    "securityName": "Common Stock",
                    "url": "https://sec.gov/...",
                }
            )
        ]

        result = await get_insider_trades(symbol="AAPL", ctx=ctx)

        assert len(result.trades) == 1
        assert result.count == 1
        assert result.page == 0
        assert isinstance(result.trades[0], InsiderTrade)
        assert result.trades[0].reporting_name == "Tim Cook"
        assert result.trades[0].transaction_type == "S-Sale"
        assert result.trades[0].securities_transacted == 50000
        assert result.trades[0].url == "https://sec.gov/..."
        fmp.get_insider_trades.assert_awaited_once_with("AAPL", 20, 0)

    @pytest.mark.anyio
    async def test_uppercases_symbol(self, tracking_store: TrackingStore) -> None:
        ctx, fmp = await _make_fmp_ctx(tracking_store)
        fmp.get_insider_trades.return_value = []

        await get_insider_trades(symbol="aapl", ctx=ctx)
        fmp.get_insider_trades.assert_awaited_once_with("AAPL", 20, 0)

    @pytest.mark.anyio
    async def test_limit_passed_through(self, tracking_store: TrackingStore) -> None:
        ctx, fmp = await _make_fmp_ctx(tracking_store)
        fmp.get_insider_trades.return_value = []

        await get_insider_trades(symbol="AAPL", limit=100, ctx=ctx)
        fmp.get_insider_trades.assert_awaited_once_with("AAPL", 100, 0)

    @pytest.mark.anyio
    async def test_passes_page(self, tracking_store: TrackingStore) -> None:
        ctx, fmp = await _make_fmp_ctx(tracking_store)
        fmp.get_insider_trades.return_value = []

        await get_insider_trades(symbol="AAPL", page=2, ctx=ctx)
        fmp.get_insider_trades.assert_awaited_once_with("AAPL", 20, 2)


class TestGetLatestInsiderTrades:
    @pytest.mark.anyio
    async def test_returns_trades(self, tracking_store: TrackingStore) -> None:
        ctx, fmp = await _make_fmp_ctx(tracking_store)
        fmp.get_latest_insider_trades.return_value = [
            InsiderTrade.model_validate(
                {
                    "symbol": "NVDA",
                    "transactionDate": "2026-05-27",
                    "reportingName": "Jensen Huang",
                    "transactionType": "P-Purchase",
                    "securitiesTransacted": 10000,
                }
            )
        ]

        result = await get_latest_insider_trades(ctx=ctx)

        assert len(result.trades) == 1
        assert result.count == 1
        assert result.page == 0
        assert result.trades[0].symbol == "NVDA"
        assert result.trades[0].transaction_type == "P-Purchase"
        fmp.get_latest_insider_trades.assert_awaited_once_with(50, 0)

    @pytest.mark.anyio
    async def test_limit_passed_through(self, tracking_store: TrackingStore) -> None:
        ctx, fmp = await _make_fmp_ctx(tracking_store)
        fmp.get_latest_insider_trades.return_value = []

        await get_latest_insider_trades(limit=100, page=3, ctx=ctx)
        fmp.get_latest_insider_trades.assert_awaited_once_with(100, 3)


class TestGetCongressionalTrades:
    @pytest.mark.anyio
    async def test_returns_trades(self, tracking_store: TrackingStore) -> None:
        ctx, fmp = await _make_fmp_ctx(tracking_store)
        fmp.get_congressional_trades.return_value = [
            CongressionalTrade.model_validate(
                {
                    "chamber": "house",
                    "symbol": "PH",
                    "firstName": "David",
                    "lastName": "Taylor",
                    "type": "Purchase",
                    "amount": "$1,001 - $15,000",
                    "disclosureDate": "2026-05-29",
                    "transactionDate": "2026-05-15",
                }
            )
        ]

        result = await get_congressional_trades(ctx=ctx)

        assert len(result.trades) == 1
        assert result.count == 1
        assert result.page == 0
        assert isinstance(result.trades[0], CongressionalTrade)
        assert result.trades[0].politician_name == "David Taylor"
        assert result.trades[0].transaction_type == "Purchase"
        fmp.get_congressional_trades.assert_awaited_once_with("both", None, None, 50, 0)

    @pytest.mark.anyio
    async def test_uppercases_symbol_and_passes_filters(
        self, tracking_store: TrackingStore
    ) -> None:
        ctx, fmp = await _make_fmp_ctx(tracking_store)
        fmp.get_congressional_trades.return_value = []

        await get_congressional_trades(
            chamber="senate", symbol="nvda", politician="Boozman", limit=100, ctx=ctx
        )
        fmp.get_congressional_trades.assert_awaited_once_with("senate", "NVDA", "Boozman", 100, 0)

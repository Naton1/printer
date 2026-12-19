"""Tests for the FMP API client."""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal
from unittest.mock import AsyncMock

import httpx
import pytest
from pydantic import ValidationError

from printer.support.retry import is_retryable_broker as is_retryable_fmp
from printer.trading.fundamental_client import FmpAPIError, FmpClient
from tests.helpers import make_fmp_settings


def _json_response(data: object, status: int = 200) -> httpx.Response:
    return httpx.Response(
        status_code=status,
        json=data,
        request=httpx.Request("GET", "https://test"),
    )


class TestIsRetryable:
    def test_retryable_network_error(self) -> None:
        assert is_retryable_fmp(ConnectionError("reset"))

    def test_retryable_429(self) -> None:
        assert is_retryable_fmp(FmpAPIError(429, "rate limited"))

    def test_retryable_503(self) -> None:
        assert is_retryable_fmp(FmpAPIError(503, "unavailable"))

    def test_not_retryable_400(self) -> None:
        assert not is_retryable_fmp(FmpAPIError(400, "bad request"))

    def test_not_retryable_404(self) -> None:
        assert not is_retryable_fmp(FmpAPIError(404, "not found"))

    def test_not_retryable_other(self) -> None:
        assert not is_retryable_fmp(ValueError("nope"))


class TestFmpClient:
    @pytest.fixture
    def client(self) -> FmpClient:
        settings = make_fmp_settings()
        return FmpClient(settings)

    @pytest.mark.anyio
    async def test_get_company_profile(self, client: FmpClient) -> None:
        profile_data = [
            {
                "symbol": "AAPL",
                "companyName": "Apple Inc.",
                "price": 175.43,
                "marketCap": 2750000000000,
                "sector": "Technology",
                "industry": "Consumer Electronics",
                "beta": 1.29,
            }
        ]
        client._http = AsyncMock()
        client._http.request = AsyncMock(return_value=_json_response(profile_data))

        result = await client.get_company_profile("AAPL")
        assert result.symbol == "AAPL"
        assert result.company_name == "Apple Inc."

    @pytest.mark.anyio
    async def test_get_company_profile_not_found(self, client: FmpClient) -> None:
        client._http = AsyncMock()
        client._http.request = AsyncMock(return_value=_json_response([]))

        with pytest.raises(FmpAPIError, match="No profile found"):
            await client.get_company_profile("INVALID")

    @pytest.mark.anyio
    async def test_get_company_profile_tolerates_null_fields(self, client: FmpClient) -> None:
        """Null string/bool fields fall back to the field default rather than failing validation."""
        profile_data = [
            {
                "symbol": "AAPL",
                "companyName": "Apple Inc.",
                "country": None,
                "isEtf": None,
                "isActivelyTrading": None,
            }
        ]
        client._http = AsyncMock()
        client._http.request = AsyncMock(return_value=_json_response(profile_data))

        result = await client.get_company_profile("AAPL")
        assert result.symbol == "AAPL"
        assert result.country == ""
        assert result.is_etf is False
        assert result.is_actively_trading is True

    @pytest.mark.anyio
    async def test_get_earnings_calendar(self, client: FmpClient) -> None:
        data = [
            {"date": "2026-03-20", "symbol": "AAPL", "epsEstimated": 1.62},
            {"date": "2026-03-21", "symbol": "MSFT", "epsEstimated": 3.10},
        ]
        client._http = AsyncMock()
        client._http.request = AsyncMock(return_value=_json_response(data))

        result = await client.get_earnings_calendar(date(2026, 3, 20), date(2026, 3, 21))
        assert len(result) == 2
        assert result[0].symbol == "AAPL"
        call = client._http.request.await_args
        assert call.args[1] == "/stable/earnings-calendar"

    @staticmethod
    def _serve_capped_calendar(
        client: FmpClient, rows_per_day: dict[date, int], monkeypatch: pytest.MonkeyPatch
    ) -> list[tuple[str, str]]:
        """Serve the calendar the way FMP does: latest dates first, cut at a 40-row cap.
        Symbols repeat in pairs on a day, as FMP lists some companies twice.

        Returns the (from, to) of each request made.
        """
        cap = 40
        monkeypatch.setattr("printer.trading.fundamental_client.EARNINGS_CALENDAR_MAX_ROWS", cap)
        requests: list[tuple[str, str]] = []

        async def request(method: str, path: str, *, params: dict[str, str]) -> httpx.Response:
            requests.append((params["from"], params["to"]))
            lo, hi = date.fromisoformat(params["from"]), date.fromisoformat(params["to"])
            rows = [
                {"date": day.isoformat(), "symbol": f"S{i // 2}"}
                for day, n in sorted(rows_per_day.items(), reverse=True)
                if lo <= day <= hi
                for i in range(n)
            ]
            return _json_response(rows[:cap])

        client._http = AsyncMock()
        client._http.request = AsyncMock(side_effect=request)
        return requests

    async def test_earnings_calendar_range_returns_every_event_under_the_row_cap(
        self, client: FmpClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        start = date(2026, 11, 1)
        days = [start + timedelta(days=i) for i in range(30)]
        # A heavy week fills a chunk past the cap on its own.
        rows_per_day = {d: 6 if date(2026, 11, 9) <= d <= date(2026, 11, 16) else 2 for d in days}
        requests = self._serve_capped_calendar(client, rows_per_day, monkeypatch)

        result = await client.get_earnings_calendar(days[0], days[-1])

        expected = [
            (f"S{i // 2}", d.isoformat()) for d, n in rows_per_day.items() for i in range(n)
        ]
        assert len(expected) == 92
        assert sorted((e.symbol, e.date) for e in result) == sorted(expected)
        assert len(requests) == 6  # four week-long chunks, the heavy one split in two

    async def test_earnings_calendar_default_week_is_one_request(
        self, client: FmpClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The tool's default window, today through today+7, is eight calendar days."""
        days = [date(2026, 11, 2) + timedelta(days=i) for i in range(8)]
        requests = self._serve_capped_calendar(client, dict.fromkeys(days, 3), monkeypatch)

        result = await client.get_earnings_calendar(days[0], days[-1])

        assert len(result) == 24
        assert requests == [("2026-11-02", "2026-11-09")]

    async def test_earnings_calendar_day_at_the_cap_raises(
        self, client: FmpClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        day = date(2026, 11, 2)
        self._serve_capped_calendar(client, {day: 40}, monkeypatch)

        with pytest.raises(RuntimeError, match="row cap"):
            await client.get_earnings_calendar(day, day)

    @pytest.mark.anyio
    async def test_get_earnings_for_symbol(self, client: FmpClient) -> None:
        data = [
            {"date": "2026-04-21", "symbol": "UNH", "epsEstimated": 6.63},
            {"date": "2026-01-27", "symbol": "UNH", "epsEstimated": 2.10, "epsActual": 2.11},
        ]
        client._http = AsyncMock()
        client._http.request = AsyncMock(return_value=_json_response(data))

        result = await client.get_earnings_for_symbol("UNH")
        assert [e.date for e in result] == ["2026-04-21", "2026-01-27"]
        call = client._http.request.await_args
        assert call.args[1] == "/stable/earnings"
        assert call.kwargs["params"]["symbol"] == "UNH"
        assert call.kwargs["params"]["limit"] == 40

    @pytest.mark.anyio
    async def test_get_economic_calendar(self, client: FmpClient) -> None:
        data = [{"date": "2026-03-20", "event": "CPI", "country": "US", "impact": "High"}]
        client._http = AsyncMock()
        client._http.request = AsyncMock(return_value=_json_response(data))

        result = await client.get_economic_calendar("2026-03-20", "2026-03-27")
        assert len(result) == 1
        assert result[0].event == "CPI"

    @pytest.mark.anyio
    async def test_get_stock_screener(self, client: FmpClient) -> None:
        data = [{"symbol": "SMCI", "companyName": "Super Micro", "marketCap": 20000000000}]
        client._http = AsyncMock()
        client._http.request = AsyncMock(return_value=_json_response(data))

        result = await client.get_stock_screener(
            limit=5, market_cap_min=500000000, sector="Technology"
        )
        assert len(result) == 1

    @pytest.mark.anyio
    async def test_get_stock_screener_tolerates_null_fields(self, client: FmpClient) -> None:
        """FMP sends explicit null for missing fields — treat as absent, fall back to defaults."""
        data = [
            {
                "symbol": "SMCI",
                "companyName": "Super Micro",
                "marketCap": 20000000000,
                "country": None,
                "isEtf": None,
                "avgVolume": None,
            }
        ]
        client._http = AsyncMock()
        client._http.request = AsyncMock(return_value=_json_response(data))

        result = await client.get_stock_screener(limit=20)
        assert len(result) == 1
        assert result[0].country == ""
        assert result[0].is_etf is False
        assert result[0].average_volume == 0

    @pytest.mark.anyio
    async def test_get_stock_screener_fails_on_bad_type(self, client: FmpClient) -> None:
        """A non-null but wrong-typed value is genuine schema drift — it must still raise,
        not be silently dropped."""
        data = [{"symbol": "OK", "sector": ["unexpected", "list"]}]
        client._http = AsyncMock()
        client._http.request = AsyncMock(return_value=_json_response(data))

        with pytest.raises(ValidationError):
            await client.get_stock_screener(limit=20)

    @pytest.mark.anyio
    async def test_get_income_statement(self, client: FmpClient) -> None:
        data = [
            {
                "date": "2026-03-31",
                "symbol": "AAPL",
                "period": "Q1",
                "revenue": 94200000000,
                "netIncome": 25000000000,
            }
        ]
        client._http = AsyncMock()
        client._http.request = AsyncMock(return_value=_json_response(data))

        result = await client.get_income_statement("AAPL", "quarter", 4)
        assert len(result) == 1
        assert result[0].revenue == Decimal("94200000000")

    @pytest.mark.anyio
    async def test_get_insider_trades(self, client: FmpClient) -> None:
        data = [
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
        ]
        client._http = AsyncMock()
        client._http.request = AsyncMock(return_value=_json_response(data))

        result = await client.get_insider_trades("AAPL", limit=20)
        assert len(result) == 1
        assert result[0].reporting_name == "Tim Cook"
        assert result[0].reporting_cik == "0001663020"
        assert result[0].transaction_type == "S-Sale"
        assert result[0].securities_transacted == 50000
        assert result[0].url == "https://sec.gov/..."
        call = client._http.request.await_args
        assert call.args[1] == "/stable/insider-trading/search"

    @pytest.mark.anyio
    async def test_get_latest_insider_trades(self, client: FmpClient) -> None:
        data = [
            {
                "symbol": "NVDA",
                "filingDate": "2026-05-29",
                "transactionDate": "2026-05-27",
                "reportingName": "Jensen Huang",
                "transactionType": "P-Purchase",
                "securitiesTransacted": 10000,
                "url": "https://sec.gov/...",
            }
        ]
        client._http = AsyncMock()
        client._http.request = AsyncMock(return_value=_json_response(data))

        result = await client.get_latest_insider_trades(limit=50)
        assert len(result) == 1
        assert result[0].symbol == "NVDA"
        assert result[0].transaction_type == "P-Purchase"
        call = client._http.request.await_args
        assert call.args[1] == "/stable/insider-trading/latest"

    @pytest.mark.anyio
    async def test_get_congressional_trades_both_merges_and_sorts(self, client: FmpClient) -> None:
        senate = [
            {
                "symbol": "NVDA",
                "disclosureDate": "2026-04-14",
                "transactionDate": "2026-03-19",
                "firstName": "John",
                "lastName": "Boozman",
                "office": "John Boozman",
                "type": "Purchase",
                "amount": "$1,001 - $15,000",
                "link": "https://efdsearch.senate.gov/...",
            }
        ]
        house = [
            {
                "symbol": "PH",
                "disclosureDate": "2026-05-29",
                "transactionDate": "2026-05-15",
                "firstName": "David",
                "lastName": "Taylor",
                "type": "Purchase",
                "amount": "$1,001 - $15,000",
                "link": "https://disclosures-clerk.house.gov/...",
            }
        ]
        responses = [_json_response(senate), _json_response(house)]
        client._http = AsyncMock()
        client._http.request = AsyncMock(side_effect=responses)

        result = await client.get_congressional_trades(chamber="both")

        assert [t.chamber for t in result] == ["house", "senate"]  # newest disclosure first
        assert result[0].politician_name == "David Taylor"
        assert result[1].politician_name == "John Boozman"
        assert result[1].amount_range == "$1,001 - $15,000"
        paths = [c.args[1] for c in client._http.request.await_args_list]
        assert paths == ["/stable/senate-latest", "/stable/house-latest"]

    @pytest.mark.anyio
    async def test_get_congressional_trades_by_symbol(self, client: FmpClient) -> None:
        client._http = AsyncMock()
        client._http.request = AsyncMock(return_value=_json_response([]))

        await client.get_congressional_trades(chamber="house", symbol="NVDA")
        call = client._http.request.await_args
        assert call.args[1] == "/stable/house-trades"
        assert call.kwargs["params"]["symbol"] == "NVDA"

    @pytest.mark.anyio
    async def test_get_congressional_trades_by_name(self, client: FmpClient) -> None:
        client._http = AsyncMock()
        client._http.request = AsyncMock(return_value=_json_response([]))

        await client.get_congressional_trades(chamber="senate", name="Boozman")
        call = client._http.request.await_args
        assert call.args[1] == "/stable/senate-trades-by-name"
        assert call.kwargs["params"]["name"] == "Boozman"

    @pytest.mark.anyio
    async def test_get_congressional_trades_caps_total(self, client: FmpClient) -> None:
        """by-name/by-symbol endpoints are unbounded — limit must cap the returned rows."""
        rows = [
            {"symbol": "AB", "disclosureDate": f"2026-05-{(i % 28) + 1:02d}", "type": "Purchase"}
            for i in range(135)
        ]
        client._http = AsyncMock()
        client._http.request = AsyncMock(return_value=_json_response(rows))

        result = await client.get_congressional_trades(chamber="house", name="Pelosi", limit=20)
        assert len(result) == 20

    @pytest.mark.anyio
    async def test_http_error(self, client: FmpClient) -> None:
        error_resp = httpx.Response(
            status_code=401,
            text="Unauthorized",
            request=httpx.Request("GET", "https://test"),
        )
        client._http = AsyncMock()
        client._http.request = AsyncMock(return_value=error_resp)

        with pytest.raises(FmpAPIError, match="401"):
            await client.get_company_profile("AAPL")

    @pytest.mark.anyio
    async def test_json_error_message(self, client: FmpClient) -> None:
        error_data = {"Error Message": "Invalid API KEY"}
        client._http = AsyncMock()
        client._http.request = AsyncMock(return_value=_json_response(error_data))

        with pytest.raises(FmpAPIError, match="Invalid API KEY"):
            await client.get_company_profile("AAPL")

    @pytest.mark.anyio
    async def test_empty_response(self, client: FmpClient) -> None:
        client._http = AsyncMock()
        client._http.request = AsyncMock(return_value=_json_response([]))

        result = await client.get_economic_calendar()
        assert result == []

    @pytest.mark.anyio
    async def test_empty_body_response(self, client: FmpClient) -> None:
        """HTTP 200 with no body content returns empty list."""
        empty_resp = httpx.Response(
            status_code=200,
            content=b"",
            request=httpx.Request("GET", "https://test"),
        )
        client._http = AsyncMock()
        client._http.request = AsyncMock(return_value=empty_resp)

        result = await client.get_economic_calendar()
        assert result == []

    @pytest.mark.anyio
    async def test_close(self, client: FmpClient) -> None:
        client._http = AsyncMock()
        await client.close()
        client._http.aclose.assert_awaited_once()

    @pytest.mark.anyio
    async def test_context_manager(self) -> None:
        settings = make_fmp_settings()
        async with FmpClient(settings) as client:
            client._http = AsyncMock()
        client._http.aclose.assert_awaited_once()

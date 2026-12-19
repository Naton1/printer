"""Async client for the Financial Modeling Prep (FMP) REST API.

API docs: https://site.financialmodelingprep.com/developer/docs
"""

from __future__ import annotations

import asyncio
from datetime import date, timedelta
from decimal import Decimal
from functools import partial
from typing import Any, Literal

import httpx
import structlog
from pydantic import BaseModel

from printer.config import Settings
from printer.support.retry import AsyncHttpClient, BrokerAPIError, is_retryable_broker, retry_async
from printer.support.utils import gather_or_cancel
from printer.trading.fundamentals import (
    CompanyProfile,
    CongressionalTrade,
    EarningsEvent,
    EconomicEvent,
    IncomeStatement,
    InsiderTrade,
    ScreenerResult,
)

Chamber = Literal["senate", "house", "both"]

logger = structlog.get_logger()

_BASE_URL = "https://financialmodelingprep.com"

# An earnings-calendar response holds at most this many rows; past it FMP drops
# the earliest dates without saying so.
EARNINGS_CALENDAR_MAX_ROWS = 4000
# Widest from-to span per request: a default one-week window stays one request,
# and a peak week (~2.5k rows) stays under the cap.
_EARNINGS_CALENDAR_SPAN = timedelta(days=7)


class FmpAPIError(BrokerAPIError):
    """Error from the FMP REST API."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(status_code, f"FMP API error {status_code}: {message}")


def _bool_param(value: bool | None) -> str | None:
    """FMP's spelling of a boolean query value."""
    return None if value is None else str(value).lower()


class FmpClient(AsyncHttpClient):
    """Async wrapper around the FMP REST API."""

    def __init__(self, settings: Settings) -> None:
        self._api_key = settings.fmp_api_key.get_secret_value()
        self._http = httpx.AsyncClient(base_url=_BASE_URL, timeout=30.0)
        self._log = logger.bind(component="fmp_client")

    async def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        """Make an HTTP request, raising FmpAPIError on failure."""
        response = await self._http.request(method, path, **kwargs)
        if response.status_code >= 400:
            raise FmpAPIError(response.status_code, response.text)
        if not response.content:
            return []
        data = response.json()
        # FMP returns errors as JSON with HTTP 200 in some cases
        if isinstance(data, dict) and "Error Message" in data:
            raise FmpAPIError(400, data["Error Message"])
        return data

    async def _get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        """GET with API key injection and retry on transient errors."""
        all_params: dict[str, Any] = {"apikey": self._api_key}
        if params:
            all_params.update(params)
        return await retry_async(
            self._request,
            "GET",
            path,
            is_retryable=is_retryable_broker,
            event_name="fmp_retry",
            params=all_params,
        )

    # ── High-level methods ────────────────────────────────────────────

    def _parse_list[T: BaseModel](self, data: Any, model: type[T]) -> list[T]:
        """Parse a list of raw dicts into Pydantic models."""
        if not isinstance(data, list):
            return []
        return [model.model_validate(d) for d in data]

    async def get_earnings_calendar(self, from_date: date, to_date: date) -> list[EarningsEvent]:
        """Fetch the earnings calendar for [from_date, to_date] across all tickers.

        Fetches week-long chunks concurrently so no response hits FMP's row cap.
        """
        chunks: list[tuple[date, date]] = []
        start = from_date
        while start <= to_date:
            end = min(start + _EARNINGS_CALENDAR_SPAN, to_date)
            chunks.append((start, end))
            start = end + timedelta(days=1)
        parts = await gather_or_cancel(
            partial(self._earnings_calendar_range, *chunk) for chunk in chunks
        )
        return [e for part in parts for e in part]

    async def _earnings_calendar_range(self, start: date, end: date) -> list[EarningsEvent]:
        """One range's events, halving the range while a response comes back at the cap."""
        data = await self._get(
            "/stable/earnings-calendar", {"from": start.isoformat(), "to": end.isoformat()}
        )
        events = self._parse_list(data, EarningsEvent)
        if len(events) < EARNINGS_CALENDAR_MAX_ROWS:
            return events
        if start == end:
            msg = f"FMP earnings calendar for {start} hit its {EARNINGS_CALENDAR_MAX_ROWS}-row cap"
            raise RuntimeError(msg)
        mid = start + (end - start) // 2
        early = await self._earnings_calendar_range(start, mid)
        return [*early, *await self._earnings_calendar_range(mid + timedelta(days=1), end)]

    async def get_earnings_for_symbol(
        self,
        symbol: str,
        limit: int = 40,
    ) -> list[EarningsEvent]:
        """Fetch recent + upcoming earnings for a single symbol (most recent first)."""
        data = await self._get("/stable/earnings", {"symbol": symbol, "limit": limit})
        return self._parse_list(data, EarningsEvent)

    async def get_company_profile(self, symbol: str) -> CompanyProfile:
        """Fetch company profile for a single symbol."""
        data = await self._get("/stable/profile", {"symbol": symbol})
        if not data or not isinstance(data, list):
            raise FmpAPIError(404, f"No profile found for {symbol}")
        return CompanyProfile.model_validate(data[0])

    async def get_economic_calendar(
        self,
        from_date: str | None = None,
        to_date: str | None = None,
    ) -> list[EconomicEvent]:
        """Fetch economic calendar for a date range."""
        params: dict[str, Any] = {}
        if from_date:
            params["from"] = from_date
        if to_date:
            params["to"] = to_date
        data = await self._get("/stable/economic-calendar", params)
        return self._parse_list(data, EconomicEvent)

    async def get_stock_screener(
        self,
        *,
        limit: int,
        actively_trading: bool | None = None,
        volume_min: int | None = None,
        market_cap_min: int | None = None,
        market_cap_max: int | None = None,
        sector: str | None = None,
        industry: str | None = None,
        price_min: Decimal | None = None,
        price_max: Decimal | None = None,
        beta_min: float | None = None,
        beta_max: float | None = None,
        dividend_min: float | None = None,
        is_etf: bool | None = None,
        exchange: str | None = None,
    ) -> list[ScreenerResult]:
        """Up to ``limit`` companies, largest market cap first, passing every filter set.

        ``volume_min`` bounds average daily volume and ``dividend_min`` the annual
        dividend per share; a None filter is left off.
        """
        filters: dict[str, Any] = {
            "isActivelyTrading": _bool_param(actively_trading),
            "avgVolumeMoreThan": volume_min,
            "marketCapMoreThan": market_cap_min,
            "marketCapLowerThan": market_cap_max,
            "sector": sector,
            "industry": industry,
            "priceMoreThan": price_min,
            "priceLowerThan": price_max,
            "betaMoreThan": beta_min,
            "betaLowerThan": beta_max,
            "dividendMoreThan": dividend_min,
            "isEtf": _bool_param(is_etf),
            "exchange": exchange,
        }
        params = {"limit": limit} | {k: v for k, v in filters.items() if v is not None}
        data = await self._get("/stable/company-screener", params)
        return self._parse_list(data, ScreenerResult)

    async def get_insider_trades(
        self,
        symbol: str,
        limit: int = 20,
        page: int = 0,
    ) -> list[InsiderTrade]:
        """Fetch recent insider trades for a symbol."""
        params: dict[str, Any] = {"symbol": symbol, "limit": limit, "page": page}
        data = await self._get("/stable/insider-trading/search", params)
        return self._parse_list(data, InsiderTrade)

    async def get_latest_insider_trades(
        self,
        limit: int = 50,
        page: int = 0,
    ) -> list[InsiderTrade]:
        """Fetch the latest insider trades across all companies (market-wide feed)."""
        params: dict[str, Any] = {"limit": limit, "page": page}
        data = await self._get("/stable/insider-trading/latest", params)
        return self._parse_list(data, InsiderTrade)

    async def get_congressional_trades(
        self,
        chamber: Chamber = "both",
        symbol: str | None = None,
        name: str | None = None,
        limit: int = 50,
        page: int = 0,
    ) -> list[CongressionalTrade]:
        """Fetch recent Senate and/or House trade disclosures, newest disclosure first.

        With no `symbol`/`name`, returns the latest disclosures feed; `symbol` filters
        to one ticker and `name` filters to one politician (matched by last name).
        `limit` caps the total rows returned (the by-name/by-symbol endpoints are
        otherwise unbounded and can return hundreds of rows).
        """
        chambers: tuple[str, ...] = ("senate", "house") if chamber == "both" else (chamber,)
        per_chamber = await asyncio.gather(
            *(self._get_chamber_trades(ch, symbol, name, limit, page) for ch in chambers)
        )
        trades = [t for chamber_trades in per_chamber for t in chamber_trades]
        trades.sort(key=lambda t: t.disclosure_date, reverse=True)
        return trades[:limit]

    async def _get_chamber_trades(
        self,
        chamber: str,
        symbol: str | None,
        name: str | None,
        limit: int,
        page: int,
    ) -> list[CongressionalTrade]:
        """Fetch one chamber's disclosures, tagging each row with its chamber."""
        params: dict[str, Any]
        if symbol:
            path, params = f"/stable/{chamber}-trades", {"symbol": symbol}
        elif name:
            path, params = f"/stable/{chamber}-trades-by-name", {"name": name}
        else:
            path, params = f"/stable/{chamber}-latest", {"limit": limit, "page": page}
        data = await self._get(path, params)
        if not isinstance(data, list):
            return []
        return [CongressionalTrade.model_validate({**d, "chamber": chamber}) for d in data]

    async def get_income_statement(
        self,
        symbol: str,
        period: Literal["quarter", "annual"] = "quarter",
        limit: int = 4,
    ) -> list[IncomeStatement]:
        """Fetch income statements for a symbol."""
        params: dict[str, Any] = {"symbol": symbol, "period": period, "limit": limit}
        data = await self._get("/stable/income-statement", params)
        return self._parse_list(data, IncomeStatement)

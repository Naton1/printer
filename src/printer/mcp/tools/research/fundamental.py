"""MCP tool definitions for FMP fundamental data."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from functools import partial
from typing import Annotated, Any, Literal

import structlog
from fastmcp.exceptions import ToolError
from fastmcp.server.context import Context
from pydantic import BaseModel, Field

from printer.config import Settings
from printer.mcp.auth import MARKET_READ, tool_spec
from printer.mcp.responses import PAGE_BUDGET_CHARS, take_within_budget
from printer.mcp.state import get_lifespan_resources, require_resource
from printer.mcp.tools.market.symbols import require_symbol_cap
from printer.support.types import MarketType
from printer.support.utils import gather_or_cancel, symbols_list
from printer.trading.fundamental_client import Chamber, FmpAPIError, FmpClient
from printer.trading.fundamentals import (
    CompanyProfile,
    CongressionalTrade,
    EarningsEvent,
    EconomicEvent,
    IncomeStatement,
    InsiderTrade,
    ScreenerResult,
)
from printer.trading.sessions import trading_date


class EarningsCalendarPage(BaseModel):
    """Paginated earnings calendar."""

    events: list[EarningsEvent]
    total: int
    offset: int = 0
    has_more: bool = False


class EconomicCalendarPage(BaseModel):
    """Economic calendar events after country/impact filtering."""

    events: list[EconomicEvent]
    total: int
    truncated: bool = False  # True when events were dropped — narrow the window or filters


class ScreenerResults(BaseModel):
    """Stock screener matches."""

    results: list[ScreenerResult]
    count: int
    offset: int = 0
    has_more: bool = False


class IncomeStatements(BaseModel):
    """Income statements, most recent period first."""

    statements: list[IncomeStatement]
    count: int


class InsiderTradesPage(BaseModel):
    """Insider transactions; a full page (count == limit) suggests more on the next page."""

    trades: list[InsiderTrade]
    count: int
    page: int = 0


class CongressionalTradesPage(BaseModel):
    """Congressional trade disclosures; a full page suggests more on the next page."""

    trades: list[CongressionalTrade]
    count: int
    page: int = 0


def _get_fmp(ctx: Context) -> FmpClient:
    """Extract FMP client from the MCP lifespan context."""
    return require_resource(get_lifespan_resources(ctx).fmp_client, "FMP")


def _default_date_range() -> tuple[str, str]:
    """Return (today, today+14 days) as YYYY-MM-DD strings."""
    # UTC, unlike the earnings default: FMP's economic-calendar times are UTC.
    today = datetime.now(UTC).date()
    return today.isoformat(), (today + timedelta(days=14)).isoformat()


def _parse_date(value: str, name: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError:
        raise ToolError(f"Invalid {name} {value!r}: must be YYYY-MM-DD") from None


async def _earnings_report(fmp: FmpClient, ticker: str) -> list[EarningsEvent]:
    """*ticker*'s recent and upcoming reports; an FMP refusal names the ticker."""
    try:
        return await fmp.get_earnings_for_symbol(ticker)
    except FmpAPIError as e:
        raise ToolError(f"{ticker}: {e}") from None


def _filter_by_date_window[T: (EarningsEvent, EconomicEvent)](
    events: list[T], from_date: str, to_date: str
) -> list[T]:
    """Filter events whose `.date` (YYYY-MM-DD or ISO timestamp) falls in [from_date, to_date]."""
    return [e for e in events if from_date <= e.date[:10] <= to_date]


# ── Tool implementations ─────────────────────────────────────────────


logger = structlog.get_logger()


def _has_fmp(settings: Settings) -> bool:
    return settings.has_fmp


_MAX_ECONOMIC_EVENTS = 500
_MAX_EARNINGS_SYMBOLS = 50
_DEFAULT_ECON_COUNTRIES = "US,EU,UK,JP,CN"
_IMPACT_LEVELS = {"High": {"High"}, "Medium": {"High", "Medium"}, "Low": {"High", "Medium", "Low"}}


@tool_spec(MARKET_READ, market=MarketType.STOCKS, tags="fundamentals", requires=_has_fmp)
async def get_earnings_calendar(
    from_date: Annotated[
        str | None,
        Field(description="Start date YYYY-MM-DD (default: today)"),
    ] = None,
    to_date: Annotated[
        str | None,
        Field(description="End date YYYY-MM-DD (default: +7 days)"),
    ] = None,
    symbol: Annotated[
        str | None,
        Field(description=f"Ticker, or comma-separated tickers (up to {_MAX_EARNINGS_SYMBOLS})"),
    ] = None,
    limit: Annotated[
        int,
        Field(description="Max events returned (default: 100, max: 500)", ge=1, le=500),
    ] = 100,
    offset: Annotated[
        int,
        Field(description="Offset for paging through results (default: 0)", ge=0),
    ] = 0,
    *,
    ctx: Context,
) -> EarningsCalendarPage:
    """Get upcoming and recent earnings reports via FMP (Financial Modeling Prep).

    Returns earnings dates, EPS/revenue estimates, and actuals (if reported).
    Use to find who reports this week, check consensus before earnings, or
    review post-earnings results.

    Results are paged and size-bounded: `total` counts every matching event,
    and a page can hold fewer than `limit`. When has_more=true, continue from
    offset + len(events), narrow `from_date`/`to_date`, or filter by `symbol`.
    """
    fmp = _get_fmp(ctx)
    tickers = list(dict.fromkeys(s.upper() for s in symbols_list(symbol)))
    require_symbol_cap(tickers, _MAX_EARNINGS_SYMBOLS)
    today = trading_date(datetime.now(UTC))
    start = _parse_date(from_date, "from_date") if from_date else today
    end = _parse_date(to_date, "to_date") if to_date else today + timedelta(days=7)
    try:
        if tickers:
            # FMP's /earnings-calendar ignores the symbol param. Use the per-ticker
            # Earnings Report endpoint and filter to the requested window.
            reports = await gather_or_cancel(partial(_earnings_report, fmp, t) for t in tickers)
            events = _filter_by_date_window(
                [e for report in reports for e in report], start.isoformat(), end.isoformat()
            )
        else:
            events = await fmp.get_earnings_calendar(from_date=start, to_date=end)
    except FmpAPIError as e:
        raise ToolError(str(e)) from None

    events.sort(key=lambda e: e.date)
    page, _ = take_within_budget(events[offset : offset + limit], PAGE_BUDGET_CHARS)
    return EarningsCalendarPage(
        events=page,
        total=len(events),
        offset=offset,
        has_more=offset + len(page) < len(events),
    )


@tool_spec(MARKET_READ, market=MarketType.STOCKS, tags="fundamentals", requires=_has_fmp)
async def get_company_profile(
    symbol: Annotated[str, Field(description="Stock ticker (e.g. 'AAPL')")],
    ctx: Context,
) -> CompanyProfile:
    """Get company fundamentals via FMP — sector, market cap, beta, price, and more.

    Returns company name, description, sector, industry, market cap, price,
    beta, volume, dividend, exchange, CEO, employee count, and IPO date.
    Useful before any trade to get context on what you're trading.
    """
    fmp = _get_fmp(ctx)
    try:
        return await fmp.get_company_profile(symbol.upper())
    except FmpAPIError as e:
        raise ToolError(str(e)) from None


@tool_spec(MARKET_READ, tags="fundamentals", requires=_has_fmp)
async def get_economic_calendar(
    from_date: Annotated[
        str | None,
        Field(description="Start date YYYY-MM-DD (default: today)"),
    ] = None,
    to_date: Annotated[
        str | None,
        Field(description="End date YYYY-MM-DD (default: +14 days)"),
    ] = None,
    country: Annotated[
        str | None,
        Field(description="Comma-separated country codes, or 'all' (default: US,EU,UK,JP,CN)"),
    ] = None,
    impact: Annotated[
        str | None,
        Field(description="Minimum impact: 'High', 'Medium', or 'Low' (default: 'Medium')"),
    ] = None,
    *,
    ctx: Context,
) -> EconomicCalendarPage:
    """Get upcoming economic events via FMP — CPI, FOMC, jobs, GDP, PMI, and more.

    Returns UTC event times, consensus estimates, prior values, actuals
    (populated once released), and impact level. To read a print that just dropped, set
    from_date a day or two back — past-dated events carry the released actual.
    Essential for macro-aware strategies and timing around data releases.

    By default, filters to major markets (US, EU, UK, JP, CN) and Medium+
    impact (drops noisy Low-tier prints like CFTC positions, vehicle sales).
    Use country='all' for global events, or specify exact countries. Use
    impact='High' for only top-tier events (CPI, NFP, FOMC), or impact='Low'
    if you specifically want the firehose.

    In the result, total counts every matching event; truncated=true means
    only the first 500 are shown — narrow the window or filters for the rest.
    """
    fmp = _get_fmp(ctx)
    default_from, default_to = _default_date_range()
    effective_from = from_date or default_from
    effective_to = to_date or default_to
    try:
        events = await fmp.get_economic_calendar(
            from_date=effective_from,
            to_date=effective_to,
        )
    except FmpAPIError as e:
        raise ToolError(str(e)) from None

    # Client-side date filtering — FMP sometimes returns data outside the range
    events = _filter_by_date_window(events, effective_from, effective_to)

    # Country filtering (default: major markets)
    country_raw = country or _DEFAULT_ECON_COUNTRIES
    if country_raw.strip().lower() != "all":
        allowed_countries = {c.strip().upper() for c in country_raw.split(",")}
        events = [e for e in events if e.country in allowed_countries]

    # Impact filtering — default to Medium+ to drop noisy Low-tier prints.
    impact_key = (impact or "Medium").strip().capitalize()
    allowed_impacts = _IMPACT_LEVELS.get(impact_key)
    if allowed_impacts is None:
        raise ToolError(f"Invalid impact level '{impact}'. Use 'High', 'Medium', or 'Low'")
    events = [e for e in events if e.impact in allowed_impacts]
    now = datetime.now(UTC)
    events = [e.as_of(now) for e in events]

    # Cap results
    total = len(events)
    if total > _MAX_ECONOMIC_EVENTS:
        events = events[:_MAX_ECONOMIC_EVENTS]
        logger.warning(
            "economic_calendar_truncated",
            total=total,
            limit=_MAX_ECONOMIC_EVENTS,
            country=country_raw,
            impact=impact,
        )

    return EconomicCalendarPage(events=events, total=total, truncated=len(events) < total)


@tool_spec(MARKET_READ, market=MarketType.STOCKS, tags="fundamentals", requires=_has_fmp)
async def screen_stocks(
    market_cap_min: Annotated[
        int | None,
        Field(description="Min market cap in dollars (e.g. 500000000 for $500M)"),
    ] = None,
    market_cap_max: Annotated[
        int | None,
        Field(description="Max market cap in dollars (e.g. 5000000000 for $5B)"),
    ] = None,
    sector: Annotated[
        str | None,
        Field(
            description="Sector (e.g. 'Technology', 'Healthcare', 'Energy', 'Financial Services')"
        ),
    ] = None,
    industry: Annotated[
        str | None,
        Field(description="Industry filter"),
    ] = None,
    volume_min: Annotated[
        int | None,
        Field(description="Min average daily volume, in shares"),
    ] = None,
    price_min: Annotated[
        Decimal | None,
        Field(description="Min stock price"),
    ] = None,
    price_max: Annotated[
        Decimal | None,
        Field(description="Max stock price"),
    ] = None,
    beta_min: Annotated[
        float | None,
        Field(description="Min beta"),
    ] = None,
    beta_max: Annotated[
        float | None,
        Field(description="Max beta"),
    ] = None,
    dividend_min: Annotated[
        float | None,
        Field(description="Min annual dividend $/share"),
    ] = None,
    is_etf: Annotated[
        bool | None,
        Field(description="True for ETFs only, False to exclude ETFs"),
    ] = None,
    exchange: Annotated[
        str | None,
        Field(description="Exchange (e.g. 'NYSE', 'NASDAQ')"),
    ] = None,
    limit: Annotated[
        int,
        Field(description="Max results (default 20, max 200)", ge=1, le=200),
    ] = 20,
    offset: Annotated[
        int,
        Field(description="Number of results to skip for pagination", ge=0),
    ] = 0,
    *,
    ctx: Context,
) -> ScreenerResults:
    """Screen actively traded stocks via FMP by market cap, sector, volume, price, beta, and more.

    Results are sorted by market cap, largest first. Each includes symbol,
    company name, market cap, sector, industry, price, beta, average_volume
    (daily), volume (current or latest session), dividend, and exchange. Great
    for finding small-caps in a sector, dividend payers, low-beta defensives, etc.

    Results are paged and size-bounded: a page can hold fewer than `limit`.
    When has_more=true, continue from offset + len(results).
    """
    fmp = _get_fmp(ctx)
    try:
        results = await fmp.get_stock_screener(
            # FMP's screener has no offset: fetch through this page, plus one row
            # that shows whether more remain.
            limit=offset + limit + 1,
            actively_trading=True,
            # A zero average volume marks untradeable mutual funds; ETFs and closed-end funds trade.
            volume_min=volume_min if volume_min is not None else 1,
            market_cap_min=market_cap_min,
            market_cap_max=market_cap_max,
            sector=sector,
            industry=industry,
            price_min=price_min,
            price_max=price_max,
            beta_min=beta_min,
            beta_max=beta_max,
            dividend_min=dividend_min,
            is_etf=is_etf,
            exchange=exchange,
        )
    except FmpAPIError as e:
        raise ToolError(str(e)) from None
    page, _ = take_within_budget(results[offset : offset + limit], PAGE_BUDGET_CHARS)
    return ScreenerResults(
        results=page,
        count=len(page),
        offset=offset,
        has_more=offset + len(page) < len(results),
    )


@tool_spec(MARKET_READ, market=MarketType.STOCKS, tags="fundamentals", requires=_has_fmp)
async def get_income_statement(
    symbol: Annotated[str, Field(description="Stock ticker (e.g. 'AAPL')")],
    period: Annotated[
        Literal["quarter", "annual"],
        Field(description="'quarter' or 'annual'"),
    ] = "quarter",
    limit: Annotated[
        int,
        Field(description="Number of periods to return (default 4, max 120)", ge=1, le=120),
    ] = 4,
    *,
    ctx: Context,
) -> IncomeStatements:
    """Get income statements via FMP — revenue, margins, earnings, and key financial metrics.

    Returns quarterly or annual financials. Use for fundamental analysis:
    revenue trends, margin expansion/compression, earnings quality, R&D spend.
    """
    fmp = _get_fmp(ctx)
    try:
        statements = await fmp.get_income_statement(symbol.upper(), period, limit)
    except FmpAPIError as e:
        raise ToolError(str(e)) from None
    return IncomeStatements(statements=statements, count=len(statements))


@tool_spec(MARKET_READ, market=MarketType.STOCKS, tags="fundamentals", requires=_has_fmp)
async def get_insider_trades(
    symbol: Annotated[str, Field(description="Stock ticker (e.g. 'AAPL')")],
    limit: Annotated[
        int,
        Field(description="Max transactions to return (default 20, max 100)", ge=1, le=100),
    ] = 20,
    page: Annotated[
        int,
        Field(description="Page number for pagination (0-indexed, default 0)"),
    ] = 0,
    *,
    ctx: Context,
) -> InsiderTradesPage:
    """Get recent insider trades via FMP — who's buying and selling, and how much.

    Returns SEC Form 4 filings with: transaction date, insider name and SEC
    identifier (reporting CIK), buy/sell type, shares transacted, total shares
    owned after, security type (common stock vs options/RSUs), transaction
    price (when available — may be absent), and a link to the SEC filing.
    Use page to look further back in history (page=1 gets the next batch).
    """
    fmp = _get_fmp(ctx)
    try:
        trades = await fmp.get_insider_trades(symbol.upper(), limit, page)
    except FmpAPIError as e:
        raise ToolError(str(e)) from None
    return InsiderTradesPage(trades=trades, count=len(trades), page=page)


@tool_spec(MARKET_READ, market=MarketType.STOCKS, tags="fundamentals", requires=_has_fmp)
async def get_latest_insider_trades(
    limit: Annotated[
        int,
        Field(description="Max transactions to return (default 50, max 100)", ge=1, le=100),
    ] = 50,
    page: Annotated[
        int,
        Field(description="Page number for pagination (0-indexed, default 0)"),
    ] = 0,
    *,
    ctx: Context,
) -> InsiderTradesPage:
    """Get the most recent insider trades across the whole market via FMP — a discovery feed.

    Unlike get_insider_trades (which needs a ticker), this is the market-wide
    stream of the latest SEC Form 4 filings, newest first — use it to spot which
    companies insiders are buying or selling right now without knowing the symbol
    in advance. Filings carry a ~2-business-day disclosure lag.

    Each entry has: symbol, transaction date, insider name and SEC identifier
    (reporting CIK), buy/sell type (e.g. 'P-Purchase', 'S-Sale'), shares
    transacted, total shares owned after, security type (common stock vs
    options/RSUs), transaction price (when available), and a link to the SEC
    filing. Raise page to walk further back.
    """
    fmp = _get_fmp(ctx)
    try:
        trades = await fmp.get_latest_insider_trades(limit, page)
    except FmpAPIError as e:
        raise ToolError(str(e)) from None
    return InsiderTradesPage(trades=trades, count=len(trades), page=page)


@tool_spec(MARKET_READ, market=MarketType.STOCKS, tags="fundamentals", requires=_has_fmp)
async def get_congressional_trades(
    chamber: Annotated[
        Chamber,
        Field(description="Which chamber to pull from (default 'both')"),
    ] = "both",
    symbol: Annotated[
        str | None,
        Field(description="Filter to one ticker (e.g. 'NVDA'); omit for the latest feed"),
    ] = None,
    politician: Annotated[
        str | None,
        Field(description="Filter to one member by last name (e.g. 'Pelosi'); omit for all"),
    ] = None,
    limit: Annotated[
        int,
        Field(
            description="Max disclosures returned, newest first (default 50, max 100)",
            ge=1,
            le=100,
        ),
    ] = 50,
    page: Annotated[
        int,
        Field(description="Page number for the latest feed (0-indexed, default 0)"),
    ] = 0,
    *,
    ctx: Context,
) -> CongressionalTradesPage:
    """Get recent US congressional stock trades (STOCK Act disclosures) via FMP.

    Returns Senate and/or House members' disclosed transactions, sorted newest
    disclosure first. With no filter it's the latest-disclosures feed; pass
    `symbol` to see who in Congress traded a ticker, or `politician` (last name)
    to follow one member.

    Each entry has: chamber, politician name, office, district, ticker, asset
    description and type, owner (Self/Spouse/Joint), transaction type
    (Purchase/Sale/Exchange), transaction date, disclosure date, a dollar amount
    *range* (e.g. '$1,001 - $15,000' — exact size is not disclosed), and a link
    to the filing. The disclosure date often trails the transaction date by
    weeks (the law allows up to ~45 days), so the data is inherently lagged.
    """
    fmp = _get_fmp(ctx)
    try:
        trades = await fmp.get_congressional_trades(
            chamber,
            symbol.upper() if symbol else None,
            politician,
            limit,
            page,
        )
    except FmpAPIError as e:
        raise ToolError(str(e)) from None
    return CongressionalTradesPage(trades=trades, count=len(trades), page=page)


# ── Tool registration ─────────────────────────────────────────────────

FUNDAMENTAL_TOOLS: tuple[Callable[..., Any], ...] = (
    get_economic_calendar,
    get_earnings_calendar,
    get_company_profile,
    screen_stocks,
    get_income_statement,
    get_insider_trades,
    get_latest_insider_trades,
    get_congressional_trades,
)

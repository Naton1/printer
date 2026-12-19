"""Market-data passthrough for the per-market tool wrappers.

Thin adapters over the market-data client: quotes, bars, snapshots, assets,
option chains, technicals, news. No risk or order-book involvement, which is why
they live apart from the order paths in ``execution``.
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import Awaitable
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Literal

import structlog
from fastmcp.exceptions import ToolError
from fastmcp.server.context import Context

from printer.mcp.responses import (
    AssetList,
    BarList,
    MultiBarList,
    MultiSnapshots,
    MultiTechnicals,
    NewsList,
    OptionChainList,
    QuoteList,
)
from printer.mcp.state import EquityServerState, OptionsServerState, StockServerState, get_state
from printer.mcp.tools.market.symbols import canonical_symbol, require_symbol_cap
from printer.support.text import html_to_markdown, truncate
from printer.support.types import MarketType, OptionType
from printer.support.utils import cancel_and_gather, clamp, error_text, pluralize, symbols_list
from printer.trading.market_data import BAR_MINUTES, is_intraday
from printer.trading.models import (
    AssetInfo,
    Bar,
    MarketSnapshot,
    NewsArticle,
    Quote,
)
from printer.trading.sessions import fetch_latest_session_open, trading_date
from printer.trading.technicals import TechnicalSnapshot, compute_technicals

logger = structlog.get_logger()

BarTimeframe = Literal["1Min", "5Min", "15Min", "30Min", "1Hour", "1Day", "1Week", "1Month"]


# Per-call cap on symbols * limit for multi-symbol bars: at ~155 chars per bar plus
# ~45 per symbol, a full call stays well under the ~50k chars at which harnesses
# spill a tool result to a file.
MULTI_BARS_MAX = 200

# Per-call ticker caps. Snapshots (~840 chars each, measured) fill PAGE_BUDGET_CHARS
# at 40; technicals (~370) are bound by the bar fetch instead — 50 tickers x 400
# bars, enough for a 200-period average with warm-up.
MULTI_SNAPSHOTS_SYMBOLS_MAX = 40
MULTI_TECHNICALS_SYMBOLS_MAX = 50
MULTI_TECHNICALS_LIMIT_MAX = 400

# Spans a long weekend, so a small daily limit still reaches the last session.
_MIN_DAILY_LOOKBACK = timedelta(days=5)
_REGULAR_SESSION_MINUTES = 390


_NEWS_EXCERPT_MARKER = "… [excerpt — narrow the query or open the url for full text]"
# Total content budget shared across all articles in one news result, kept well
# under the harness's per-tool-result token ceiling so a large include_content
# request never has to spill to a file the agent can't re-read. Each article with
# content gets an equal share; broker article bodies are HTML, so they're converted
# to markdown (same as fetch_webpage) before bounding.
_NEWS_CONTENT_BUDGET_CHARS = 45_000


async def get_quote_impl(
    ctx: Context,
    *,
    symbol: str,
    market: MarketType,
) -> Quote:
    """Get latest quote (bid/ask) for a single symbol."""
    symbol = canonical_symbol(symbol, market)
    state: EquityServerState = get_state(ctx, market=market)
    return await state.market_data.get_latest_quote(symbol)


async def get_quotes_impl(
    ctx: Context,
    *,
    symbols: str,
    market: MarketType,
) -> QuoteList:
    """Get latest quotes for multiple symbols (comma-separated)."""
    state: EquityServerState = get_state(ctx, market=market)
    quotes = await state.market_data.get_latest_quotes(_symbol_list(symbols, state.market))
    return QuoteList(quotes=quotes)


def _symbol_list(symbols: str, market: MarketType, *, max_symbols: int | None = None) -> list[str]:
    """Parse a comma-separated ticker list, uppercased and de-duplicated in order.

    Stock share classes take the broker's dot form (BRK-B -> BRK.B): the dash
    form screeners print fails a whole multi-symbol request at the broker.
    """
    raw = list(dict.fromkeys(s.upper() for s in symbols_list(symbols)))
    if not raw:
        raise ToolError("At least one symbol must be provided")
    if max_symbols is not None:
        require_symbol_cap(raw, max_symbols)
    return list(dict.fromkeys(canonical_symbol(s, market) for s in raw))


async def get_asset_impl(
    ctx: Context | None,
    *,
    symbol: str,
    market: MarketType,
) -> AssetInfo:
    """Look up asset info by symbol."""
    sym = canonical_symbol(symbol, market)
    state: EquityServerState = get_state(ctx, market=market)
    try:
        return await state.broker.get_asset(sym)
    except state.broker_errors as e:
        if state.broker.error_status_code(e) == 404:
            raise ToolError(f"Asset not found: {symbol}") from e
        raise


async def get_assets_impl(
    ctx: Context | None,
    *,
    asset_class: str,
    market: MarketType,
) -> AssetList:
    """List tradeable assets filtered by asset class."""
    state: EquityServerState = get_state(ctx, market=market)
    assets = await state.broker.get_assets(asset_class=asset_class, status="active")
    tradeable = [a for a in assets if a.tradable]
    return AssetList(assets=tradeable)


async def get_bars_impl(
    ctx: Context | None,
    *,
    symbol: str,
    timeframe: str = "1Day",
    limit: int = 30,
    market: MarketType,
) -> BarList:
    """Get historical OHLCV bars for a symbol."""
    symbol = canonical_symbol(symbol, market)
    state: EquityServerState = get_state(ctx, market=market)
    start = _bars_start(timeframe, limit)
    bars = await state.market_data.get_bars(
        symbol,
        timeframe=timeframe,
        start=start,
        limit=clamp(limit, hi=1000),
    )
    return _bar_list(bars, timeframe)


async def get_multi_bars_impl(
    ctx: Context | None,
    *,
    symbols: str,
    timeframe: str = "1Day",
    limit: int = 30,
    market: MarketType,
) -> MultiBarList:
    """Get the newest *limit* OHLCV bars for each of several symbols (comma-separated)."""
    state: EquityServerState = get_state(ctx, market=market)
    symbol_list = _symbol_list(symbols, state.market)
    total = len(symbol_list) * limit
    if total > MULTI_BARS_MAX:
        raise ToolError(
            f"{pluralize(len(symbol_list), 'symbol')} at limit {limit} is {total} bars, over "
            f"the {MULTI_BARS_MAX}-bar per-call cap — send at most "
            f"{pluralize(MULTI_BARS_MAX // limit, 'symbol')} per call at this limit."
        )
    by_symbol = await state.market_data.get_multi_bars(
        symbol_list,
        timeframe=timeframe,
        start=_bars_start(timeframe, limit),
        limit=limit,
    )
    return MultiBarList(
        bars={s: _bar_list(by_symbol[s], timeframe) for s in symbol_list if s in by_symbol},
        no_bars=[s for s in symbol_list if s not in by_symbol],
    )


def _bar_list(bars: list[Bar], timeframe: str) -> BarList:
    """Wrap bars with whether the newest one's period is still open."""
    forming = False
    if bars:
        per_bar = timedelta(minutes=BAR_MINUTES.get(timeframe, 1440))
        forming = max(bars, key=lambda b: b.timestamp).is_forming(per_bar, datetime.now(UTC))
    return BarList(bars=bars, forming_last_bar=forming)


async def get_snapshot_impl(
    ctx: Context,
    *,
    symbol: str,
    market: MarketType,
) -> MarketSnapshot:
    """Get real-time snapshot for a symbol."""
    symbol = canonical_symbol(symbol, market)
    state: EquityServerState = get_state(ctx, market=market)
    return await state.market_data.get_snapshot(symbol)


async def get_snapshots_impl(
    ctx: Context,
    *,
    symbols: str,
    market: MarketType,
) -> MultiSnapshots:
    """Get real-time snapshots for several symbols (comma-separated)."""
    state: EquityServerState = get_state(ctx, market=market)
    symbol_list = _symbol_list(symbols, state.market, max_symbols=MULTI_SNAPSHOTS_SYMBOLS_MAX)
    snapshots = {s.symbol: s for s in await state.market_data.get_snapshots(symbol_list)}
    return MultiSnapshots(
        snapshots=snapshots, not_found=[s for s in symbol_list if s not in snapshots]
    )


async def get_chain_impl(
    ctx: Context | None,
    *,
    underlying: str,
    expiration_date: str | None = None,
    option_type: OptionType | None = None,
    strike_min: Decimal | None = None,
    strike_max: Decimal | None = None,
    limit: int = 100,
) -> OptionChainList:
    """Fetch the option chain for an underlying, with embedded spot price.

    Calls the options market-data client for the chain (Greeks/IV included)
    and the stocks market-data client for the underlying spot price (chain
    endpoint doesn't include it).  Returns both in a single payload so the
    agent can reason about moneyness/strike selection without a second tool
    call.
    """
    state: OptionsServerState = get_state(ctx, market=MarketType.OPTIONS)
    # STOCKS state guaranteed by Strategy._validate_markets.
    stocks_state: StockServerState = get_state(ctx, market=MarketType.STOCKS)
    sym = underlying.upper()
    # Outer try/finally cancels the sibling on any failure (gather doesn't).
    chain_task = asyncio.create_task(
        state.market_data.get_chain(
            sym,
            expiration_date=expiration_date,
            option_type=option_type,
            strike_min=strike_min,
            strike_max=strike_max,
            limit=limit,
        )
    )
    quote_task = asyncio.create_task(stocks_state.market_data.get_latest_quote(sym))
    try:
        try:
            contracts = await chain_task
        except ValueError as e:
            # Truncated chains and other client-side validation errors surface here.
            raise ToolError(str(e)) from e
        try:
            quote = await quote_task
        except Exception as e:
            raise ToolError(f"Underlying quote failed for {sym}: {e}") from e
    finally:
        await cancel_and_gather(chain_task, quote_task)
    return OptionChainList(
        underlying=sym,
        underlying_price=quote.mid_price,
        underlying_quote_timestamp=quote.timestamp,
        contracts=contracts,
    )


def _bars_start(timeframe: str, limit: int, *, now: datetime | None = None) -> datetime:
    """Start of a window holding at least the newest *limit* bars.

    Intraday fetches read newest-first and stop at *limit*, so a wide window
    costs nothing: it is sized for stock and option bars, which only print in
    sessions — twice the regular sessions the bars fill, widened to calendar
    days across weekends and holidays — and round-the-clock crypto fills it
    sooner. Daily and longer bars get twice their span, at least a long weekend.
    """
    now = now or datetime.now(UTC)
    per_bar = BAR_MINUTES[timeframe]
    if not is_intraday(timeframe):
        return now - max(timedelta(minutes=per_bar * limit * 2), _MIN_DAILY_LOOKBACK)
    session_bars = math.ceil(_REGULAR_SESSION_MINUTES / per_bar)
    sessions = 2 * math.ceil(limit / session_bars)
    return now - timedelta(days=math.ceil(sessions * 7 / 5) + 4)


async def _latest_session_open(state: StockServerState) -> datetime | None:
    """When the latest completed session opened; None when the calendar can't say."""
    calendar_errors: tuple[type[BaseException], ...] = (*state.broker_errors, ValueError)
    try:
        return await fetch_latest_session_open(state.broker)
    except calendar_errors as e:
        # The date label is optional: rows go out undated rather than failing the call.
        logger.warning("technicals_calendar_unavailable", error=error_text(e))
        return None


async def _with_session_open[T](
    state: EquityServerState, fetch: Awaitable[T]
) -> tuple[T, datetime | None]:
    """*fetch*'s result plus, for stocks, when the latest completed session opened."""
    if not isinstance(state, StockServerState):  # round-the-clock crypto has no sessions
        return await fetch, None
    session_task = asyncio.create_task(_latest_session_open(state))
    try:
        return await fetch, await session_task
    finally:
        await cancel_and_gather(session_task)


def _technicals(
    bars: list[Bar], symbol: str, timeframe: str, session_open: datetime | None
) -> TechnicalSnapshot:
    """Indicators from *bars*, dated by the newest bar when it had closed by *session_open*."""
    snapshot = compute_technicals(bars, symbol, timeframe)
    period = timedelta(minutes=BAR_MINUTES[timeframe])
    if session_open is None or bars[-1].is_forming(period, session_open):
        return snapshot
    return snapshot.model_copy(update={"last_bar_date": trading_date(bars[-1].timestamp)})


async def get_technicals_impl(
    ctx: Context | None,
    *,
    symbol: str,
    timeframe: str = "1Day",
    limit: int = 200,
    market: MarketType,
) -> TechnicalSnapshot:
    """Get technical indicators for a symbol."""
    symbol = canonical_symbol(symbol, market)
    state: EquityServerState = get_state(ctx, market=market)
    bars, session_open = await _with_session_open(
        state,
        state.market_data.get_bars(
            symbol,
            timeframe=timeframe,
            start=_bars_start(timeframe, limit),
            limit=clamp(limit, hi=1000),
        ),
    )
    if not bars:
        raise ToolError(f"No bar data available for {symbol}")
    return _technicals(bars, symbol, timeframe, session_open)


async def get_multi_technicals_impl(
    ctx: Context | None,
    *,
    symbols: str,
    timeframe: str = "1Day",
    limit: int = 200,
    market: MarketType,
) -> MultiTechnicals:
    """Get technical indicators for each of several symbols (comma-separated)."""
    state: EquityServerState = get_state(ctx, market=market)
    symbol_list = _symbol_list(symbols, state.market, max_symbols=MULTI_TECHNICALS_SYMBOLS_MAX)
    by_symbol, session_open = await _with_session_open(
        state,
        state.market_data.get_multi_bars(
            symbol_list,
            timeframe=timeframe,
            start=_bars_start(timeframe, limit),
            limit=limit,
        ),
    )
    return MultiTechnicals(
        technicals={
            s: _technicals(by_symbol[s], s, timeframe, session_open)
            for s in symbol_list
            if s in by_symbol
        },
        no_bars=[s for s in symbol_list if s not in by_symbol],
    )


def _bound_news_content(articles: list[NewsArticle]) -> list[NewsArticle]:
    """Markdown-convert and bound each article's content to an equal share of the budget."""
    n = sum(1 for a in articles if a.content)
    if not n:
        return articles
    per_article = _NEWS_CONTENT_BUDGET_CHARS // n
    return [
        a.model_copy(
            update={
                "content": truncate(html_to_markdown(a.content), per_article, _NEWS_EXCERPT_MARKER)
            }
        )
        if a.content
        else a
        for a in articles
    ]


async def get_news_impl(
    ctx: Context | None,
    *,
    symbols: str = "",
    limit: int = 10,
    include_content: bool = False,
    start: str = "",
    end: str = "",
    market: MarketType,
) -> NewsList:
    """Get recent news articles, optionally filtered by symbols and time range."""
    symbol_list = [canonical_symbol(s, market) for s in symbols_list(symbols)] or None
    state: EquityServerState = get_state(ctx, market=market)
    effective_limit = clamp(limit)
    try:
        start_dt = datetime.fromisoformat(start) if start else None
        end_dt = datetime.fromisoformat(end) if end else None
    except ValueError as e:
        raise ToolError(f"Invalid date format, use ISO 8601: {e}") from e
    if start_dt is not None and start_dt.tzinfo is None:
        start_dt = start_dt.replace(tzinfo=UTC)
    if end_dt is not None and end_dt.tzinfo is None:
        end_dt = end_dt.replace(tzinfo=UTC)
    articles = await state.market_data.get_news(
        symbols=symbol_list,
        limit=effective_limit,
        include_content=include_content,
        start=start_dt,
        end=end_dt,
    )
    if include_content:
        articles = await asyncio.to_thread(_bound_news_content, articles)
    return NewsList(articles=articles)

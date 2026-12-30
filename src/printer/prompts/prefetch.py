"""Prompt-context prefetchers — the market data a cycle's prompt is built from.

These return prompt-shaped types (``MarketOverview``, ``SleepWindowContext``,
``UpcomingCatalysts``) and exist to fill the cycle prompt, so they live beside
the builder rather than in ``trading``, where they forced a trading -> prompts
import for types trading itself never uses.

All are best-effort: a failed fetch degrades that section of the prompt rather
than failing the cycle.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Awaitable, Callable, Collection, Mapping
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Any, cast

import structlog

from printer.brokers import broker_for_market, classify_symbol, required_market_data_types
from printer.brokers.base import PredictionBroker
from printer.config import RiskLimits, Settings
from printer.core.snapshot import market_data_clients
from printer.core.strategy import Strategy
from printer.prompts.builder import (
    CATALYST_WINDOW_DAYS,
    MarketOverview,
    PositionSleepSummary,
    SleepWindowContext,
    UniverseEnrichment,
    UpcomingCatalysts,
)
from printer.support.types import MarketType
from printer.support.utils import (
    ZERO,
    error_text,
    gather_bounded,
    gather_by_key,
    is_options_symbol,
    underlying_symbol,
)
from printer.trading.fundamental_client import FmpClient
from printer.trading.fundamentals import EarningsEvent, EconomicEvent
from printer.trading.market_data import MarketDataProtocol
from printer.trading.models import (
    Bar,
    MarketMover,
    MarketSnapshot,
    NewsArticle,
    OptionSnapshot,
    Position,
)
from printer.trading.prediction import ContractSide, Trade, parse_vbook_symbol
from printer.trading.sessions import ET

logger = structlog.get_logger()


# VIXY/VXX proxy VIX and UUP proxies the dollar with live intraday quotes —
# the FRED macro backdrop carries these only as prior-close EOD values.
_CROSS_ASSET_SYMBOLS = ["GLD", "IWM", "VIXY", "VXX", "UUP"]
_CRYPTO_INDEX_SYMBOLS = ["BTC/USD", "ETH/USD"]


_MAX_ENRICHMENT_SYMBOLS = 20


_MAX_SLEEP_WINDOW_POSITIONS = 8
_MAX_SLEEP_WINDOW_SECONDS = 86400  # 24h cap for sleep window lookback
_MIN_SLEEP_FOR_CONTEXT = 120  # 2 minutes

_OPTION_GREEKS_TIMEOUT_SECONDS = 8.0


_STOCK_INDEX_SYMBOLS = ["SPY", "QQQ"]

# Kalshi's largest trades page: one covers nearly every sleep window.
_TRADES_PAGE_SIZE = 1000
# Bounds prompt-build time on a market trading thousands of times an hour.
_MAX_TRADES_PAGES = 10


async def fetch_sleep_window(
    settings: Settings,
    positions: list[Position],
    markets: frozenset[MarketType],
    sleep_started_at: datetime,
    sleep_ended_at: datetime,
    *,
    prediction_broker: PredictionBroker | None = None,
    market_data: Mapping[MarketType, MarketDataProtocol] | None = None,
) -> SleepWindowContext | None:
    """Fetch price bars and news for held positions during the sleep window.

    Market-data clients and the prediction broker are optionally passed in by
    the caller (built once per cycle for HTTP pool reuse).
    When a market's client is absent from ``market_data``, a temporary client
    is built from the registry and closed on exit.

    Returns None when the window is too short, no market has credentials, or
    there is nothing to chart (nothing held and no index for the enabled
    markets). A part left with nothing to show by a failed fetch (prices or
    news) is flagged on the context; when every fetch failed, or the fetch
    itself did, it raises, so the caller marks the section unavailable.
    """
    sleep_duration = int((sleep_ended_at - sleep_started_at).total_seconds())

    if sleep_duration < _MIN_SLEEP_FOR_CONTEXT:
        return None
    if not any(broker_for_market(mt).creds_ok(settings) for mt in markets):
        return None

    capped = sleep_duration > _MAX_SLEEP_WINDOW_SECONDS
    window_start = (
        sleep_ended_at - timedelta(seconds=_MAX_SLEEP_WINDOW_SECONDS)
        if capped
        else sleep_started_at
    )
    timeframe = _bar_timeframe(min(sleep_duration, _MAX_SLEEP_WINDOW_SECONDS))

    index_symbol = _sleep_window_index(markets)
    bar_holdings, contracts = _largest_holdings(positions)
    charted = list(bar_holdings)
    if index_symbol and index_symbol not in bar_holdings:
        charted.append(index_symbol)
    if not charted and not contracts:
        return None

    # Group symbols by market — supports any MarketType (stocks/crypto/options).
    symbols_by_market: dict[MarketType, list[str]] = {}
    for sym in charted:
        if (mt := classify_symbol(sym)) is not None:
            symbols_by_market.setdefault(mt, []).append(sym)

    prediction_client: PredictionBroker | None = None
    try:
        async with market_data_clients(settings, symbols_by_market, market_data) as md:
            prediction_spec = broker_for_market(MarketType.PREDICTION)
            if contracts and prediction_spec.creds_ok(settings):
                if prediction_broker is not None:
                    prediction_client = prediction_broker
                else:
                    # Registry invariant: the broker serving PREDICTION implements PredictionBroker.
                    prediction_client = cast(
                        PredictionBroker, prediction_spec.build(settings, None)
                    )

            bar_calls: dict[str, Awaitable[list[Bar]]] = {}
            for mt, mt_symbols in symbols_by_market.items():
                if (client := md.get(mt)) is not None:
                    for symbol in mt_symbols:
                        bar_calls[symbol] = client.get_bars(
                            symbol,
                            timeframe=timeframe,
                            start=window_start,
                            end=sleep_ended_at,
                            limit=100,
                        )
            trade_calls: dict[str, Awaitable[tuple[list[Trade], str | None]]] = {}
            if prediction_client is not None:
                for vbook_sym in contracts:
                    ticker, _ = parse_vbook_symbol(vbook_sym)
                    trade_calls[vbook_sym] = prediction_client.get_trades(
                        ticker,
                        limit=_TRADES_PAGE_SIZE,
                        min_ts=int(window_start.timestamp()),
                        max_pages=_MAX_TRADES_PAGES,
                    )
            bars, trades, news = await asyncio.gather(
                gather_by_key(bar_calls),
                gather_by_key(trade_calls),
                gather_by_key(_sleep_news_calls(md, bar_holdings, window_start, sleep_ended_at)),
            )

            summaries: dict[str, PositionSleepSummary] = {}
            for symbol, bar_result in bars.items():
                if isinstance(bar_result, BaseException):
                    logger.warning(
                        "sleep_window_bars_failed", symbol=symbol, error=error_text(bar_result)
                    )
                elif bar_result:
                    summaries[symbol] = _bar_summary(symbol, bar_result)
            for vbook_sym, trade_result in trades.items():
                if isinstance(trade_result, BaseException):
                    logger.warning(
                        "sleep_window_trades_failed",
                        symbol=vbook_sym,
                        error=error_text(trade_result),
                    )
                    continue
                trades_list, cursor = trade_result
                summary = _trade_summary(
                    vbook_sym, trades_list, cursor, window_start, sleep_ended_at
                )
                if summary is not None:
                    summaries[vbook_sym] = summary
            articles: list[NewsArticle] = []
            for mt, news_result in news.items():
                if isinstance(news_result, BaseException):
                    logger.warning(
                        "sleep_window_news_failed", market=mt, error=error_text(news_result)
                    )
                else:
                    articles.extend(news_result)

            price_results = [*bars.values(), *trades.values()]
            if (failure := _total_failure([*price_results, *news.values()])) is not None:
                raise failure

            return SleepWindowContext(
                sleep_started_at=window_start,
                sleep_ended_at=sleep_ended_at,
                sleep_duration_seconds=sleep_duration,
                capped=capped,
                # Largest first, bar-priced holdings before prediction contracts.
                position_summaries=[
                    summaries[s] for s in (*bar_holdings, *contracts) if s in summaries
                ],
                index_summary=summaries.get(index_symbol) if index_symbol else None,
                news_headlines=[_headline(article) for article in articles[:5]],
                prices_unavailable=not summaries
                and any(isinstance(r, BaseException) for r in price_results),
                news_unavailable=not articles
                and any(isinstance(r, BaseException) for r in news.values()),
            )
    finally:
        if prediction_client is not None and prediction_broker is None:
            with contextlib.suppress(Exception):
                await prediction_client.close()


def _sleep_window_index(markets: frozenset[MarketType]) -> str | None:
    """The index charted beside the holdings: the first enabled market's, stocks first."""
    # Broker-sourced so symbol format matches the venue convention.
    for preferred in (MarketType.STOCKS, MarketType.CRYPTO, MarketType.OPTIONS):
        if preferred in markets:
            index_symbol = broker_for_market(preferred).default_index_symbol(preferred)
            if index_symbol is not None:
                return index_symbol
    return None


def _largest_holdings(positions: list[Position]) -> tuple[list[str], list[str]]:
    """The largest holdings by cost basis, split into those priced from bars and
    the prediction contracts, which are priced from their trades."""
    ranked = [p.symbol for p in sorted(positions, key=lambda p: abs(p.cost_basis), reverse=True)]
    contracts = [s for s in ranked if classify_symbol(s) == MarketType.PREDICTION]
    bar_holdings = [s for s in ranked if classify_symbol(s) != MarketType.PREDICTION]
    return bar_holdings[:_MAX_SLEEP_WINDOW_POSITIONS], contracts[:_MAX_SLEEP_WINDOW_POSITIONS]


def _bar_timeframe(window_seconds: int) -> str:
    if window_seconds < 3600:
        return "5Min"
    if window_seconds < 14400:
        return "15Min"
    # Also for the capped 24h window: a daily bar covers only the regular session.
    return "1Hour"


def _sleep_news_calls(
    md: Mapping[MarketType, MarketDataProtocol],
    holdings: list[str],
    start: datetime,
    end: datetime,
) -> dict[MarketType, Awaitable[list[NewsArticle]]]:
    """The news fetches on *holdings* over the window, by market.

    Only stocks and crypto have news endpoints. A held option's news is its
    underlying stock's (SPY news drives SPY call prices).
    """
    option_underliers = sorted({underlying_symbol(s) for s in holdings if is_options_symbol(s)})
    calls: dict[MarketType, Awaitable[list[NewsArticle]]] = {}
    for mt in (MarketType.STOCKS, MarketType.CRYPTO):
        client = md.get(mt)
        news_symbols = [s for s in holdings if classify_symbol(s) == mt]
        if mt == MarketType.STOCKS:
            news_symbols += [u for u in option_underliers if u not in news_symbols]
        if client and news_symbols:
            calls[mt] = client.get_news(symbols=news_symbols, limit=5, start=start, end=end)
    return calls


def _total_failure(results: Collection[object]) -> BaseException | None:
    """The first error when every fetch failed; None when one succeeded or none ran."""
    errors = [r for r in results if isinstance(r, BaseException)]
    return errors[0] if errors and len(errors) == len(results) else None


def _bar_summary(symbol: str, bars: list[Bar]) -> PositionSleepSummary:
    """The window's move from its first bar's open to its last bar's close."""
    sleep_open, sleep_close = bars[0].open, bars[-1].close
    return PositionSleepSummary(
        symbol=symbol,
        sleep_open=sleep_open,
        sleep_close=sleep_close,
        sleep_high=max(b.high for b in bars),
        sleep_low=min(b.low for b in bars),
        change=(sleep_close - sleep_open) / sleep_open if sleep_open > ZERO else ZERO,
        volume=sum((b.volume for b in bars), ZERO),
    )


def _trade_summary(
    vbook_sym: str, trades: list[Trade], cursor: str | None, start: datetime, end: datetime
) -> PositionSleepSummary | None:
    """The held side's move across the window's trades; None when none fall in it.

    A cursor left over means the page cap stopped the read before the window's
    start, so the summary names where its trades begin.
    """
    timed = [(ts, t) for t in trades if (ts := t.created_time) and start <= ts <= end]
    window_trades = [t for _, t in sorted(timed, key=lambda pair: pair[0])]
    if not window_trades:
        return None
    _, side = parse_vbook_symbol(vbook_sym)
    prices = [t.yes_price if side == ContractSide.YES else t.no_price for t in window_trades]
    s_open, s_close = prices[0], prices[-1]
    return PositionSleepSummary(
        symbol=vbook_sym,
        sleep_open=s_open,
        sleep_close=s_close,
        sleep_high=max(prices),
        sleep_low=min(prices),
        change=(s_close - s_open) / s_open if s_open > ZERO else ZERO,
        volume=Decimal(sum(t.count for t in window_trades)),
        covered_from=window_trades[0].created_time if cursor else None,
    )


def _headline(article: NewsArticle) -> str:
    line = f"{article.headline[:120]} ({article.source})"
    symbol = article.symbols[0] if article.symbols else ""
    return f"{symbol}: {line}" if symbol else line


async def fetch_market_overview(
    settings: Settings,
    markets: frozenset[MarketType],
    *,
    market_data: Mapping[MarketType, MarketDataProtocol] | None = None,
) -> MarketOverview | None:
    """Fetch broad market conditions for prompt injection.

    Market-data clients are optionally provided by the caller; otherwise
    built from the registry and closed on exit. Raises when every index
    snapshot fails, so the caller marks the section unavailable.

    Options-only strategies get a stocks-side overview anchored on the
    underlying index — ``MarketType.OPTIONS`` triggers stock snapshot fetch
    so the agent has SPY/QQQ context for moneyness reasoning.
    """
    # required_market_data_types adds STOCKS for OPTIONS sessions so options-only
    # strategies still get an underlying-index overview.
    needed = required_market_data_types(markets) & {MarketType.STOCKS, MarketType.CRYPTO}
    if not needed:
        return None
    async with market_data_clients(settings, needed, market_data) as md:
        # Gate on need, not availability: a caller may pass clients for
        # markets this strategy doesn't want an overview of.
        calls: dict[str, Awaitable[Any]] = {}
        if MarketType.STOCKS in needed and (stocks := md.get(MarketType.STOCKS)) is not None:
            calls["stock_snapshots"] = stocks.get_snapshots(_STOCK_INDEX_SYMBOLS)
            calls["movers"] = stocks.get_market_movers(top=5)
            calls["actives"] = stocks.get_most_actives(top=3)
            calls["cross_asset"] = stocks.get_snapshots(_CROSS_ASSET_SYMBOLS)
        if MarketType.CRYPTO in needed and (crypto := md.get(MarketType.CRYPTO)) is not None:
            calls["crypto_snapshots"] = crypto.get_snapshots(_CRYPTO_INDEX_SYMBOLS)
        if not calls:
            return None

        results = await gather_by_key(calls)
        # Every index snapshot failing is a failed fetch, not a calm market.
        index_keys = ("stock_snapshots", "crypto_snapshots")
        index_results = [results[k] for k in index_keys if k in results]
        if (failure := _total_failure(index_results)) is not None:
            raise failure

        def partial(key: str, error: BaseException) -> None:
            logger.warning("market_overview_fetch_partial", key=key, error=error_text(error))

        fetched = _successes(results, partial)

        index_snapshots = [snap for key in index_keys for snap in fetched.get(key, [])]
        if not index_snapshots:
            return None
        movers: dict[str, list[MarketMover]] = fetched.get("movers", {})
        return MarketOverview(
            index_snapshots=index_snapshots,
            cross_asset_snapshots=fetched.get("cross_asset", []),
            gainers=movers.get("gainers", []),
            losers=movers.get("losers", []),
            most_active=fetched.get("actives", []),
        )


def _successes[K, T](
    results: Mapping[K, T | BaseException], on_failure: Callable[[K, BaseException], object]
) -> dict[K, T]:
    """The results that aren't exceptions; each exception is passed to *on_failure*."""
    for key, result in results.items():
        if isinstance(result, BaseException):
            on_failure(key, result)
    return {key: result for key, result in results.items() if not isinstance(result, BaseException)}


async def fetch_option_greeks(
    settings: Settings,
    occ_symbols: list[str],
    *,
    market_data: Mapping[MarketType, MarketDataProtocol] | None = None,
) -> dict[str, OptionSnapshot]:
    """Per-contract IV/Greeks/quote for held option positions.

    Fetched fresh each cycle (Greeks/IV move intraday and held option counts are
    small). Best-effort: a contract whose snapshot fails is simply omitted;
    never raises. Reuses the caller's options market-data client when provided,
    else builds and closes its own.
    """
    unique = list(dict.fromkeys(occ_symbols))
    if not unique:
        return {}

    async with market_data_clients(settings, [MarketType.OPTIONS], market_data) as md:
        client = md.get(MarketType.OPTIONS)
        if client is None:
            return {}

        async def _one(occ: str) -> MarketSnapshot | None:
            # Per-contract deadline — one slow contract drops itself, not the batch.
            try:
                async with asyncio.timeout(_OPTION_GREEKS_TIMEOUT_SECONDS):
                    return await client.get_snapshot(occ)
            except Exception:
                logger.warning("option_greek_fetch_failed", symbol=occ)
                return None

        results = await gather_bounded((_one(occ) for occ in unique), return_exceptions=True)

    return {occ: r for occ, r in zip(unique, results, strict=True) if isinstance(r, OptionSnapshot)}


async def fetch_upcoming_catalysts(
    settings: Settings,
    held_symbols: list[str],
    allowed_symbols: list[str] | None,
) -> UpcomingCatalysts | None:
    """Fetch upcoming earnings and economic events for prompt injection.

    Returns None if FMP is not configured. A calendar whose fetch fails is
    flagged on the result; when both fail it raises, so the caller marks the
    section unavailable.
    """
    if not settings.has_fmp:
        return None

    client = FmpClient(settings)
    try:
        # FMP calendar dates are US-market (ET) days — anchor the window to the
        # ET date so evening cycles keep the current day's remaining catalysts.
        today = datetime.now(ET).date()
        end = today + timedelta(days=CATALYST_WINDOW_DAYS)

        # Expand OCC to underlier — earnings events are keyed by stock ticker,
        # and crypto pairs and event contracts have none. FMP writes a share class
        # with a dash: BRK-B.
        relevant_symbols: set[str] = {
            underlying_symbol(s).upper().replace(".", "-")
            for s in [*held_symbols, *(allowed_symbols or [])]
            if classify_symbol(s) not in (MarketType.CRYPTO, MarketType.PREDICTION)
        }

        # Fetch both calendars in parallel
        earnings_task = asyncio.create_task(client.get_earnings_calendar(today, end))
        economic_task = asyncio.create_task(
            client.get_economic_calendar(today.isoformat(), end.isoformat())
        )
        earnings_raw, economic_raw = await asyncio.gather(
            earnings_task, economic_task, return_exceptions=True
        )

        earnings: list[EarningsEvent] = []
        if not isinstance(earnings_raw, BaseException) and relevant_symbols:
            earnings = [e for e in earnings_raw if e.symbol.upper() in relevant_symbols]

        economic: list[EconomicEvent] = []
        if not isinstance(economic_raw, BaseException):
            # A release's general-form row (e.g. "CPI (Jul)") is often Medium
            # impact, so this may keep only its sub-metric rows.
            economic = [e for e in economic_raw if e.country == "US" and e.impact.lower() == "high"]

        for calendar, raw in (("earnings", earnings_raw), ("economic", economic_raw)):
            if isinstance(raw, BaseException):
                logger.warning("catalyst_calendar_failed", calendar=calendar, error=error_text(raw))

        # An empty result from a call that succeeded is a finding: the section
        # renders "nothing scheduled" rather than vanishing.
        if (failure := _total_failure([earnings_raw, economic_raw])) is not None:
            raise failure

        return UpcomingCatalysts(
            earnings=earnings,
            economic=economic,
            # Earnings render only for relevant symbols; with none, nothing is missing.
            earnings_unavailable=bool(relevant_symbols) and isinstance(earnings_raw, BaseException),
            economic_unavailable=isinstance(economic_raw, BaseException),
        )
    finally:
        with contextlib.suppress(Exception):
            await client.close()


async def fetch_universe_enrichment(
    settings: Settings,
    strategy: Strategy,
    risk_limits: RiskLimits,
    *,
    market_data: Mapping[MarketType, MarketDataProtocol] | None = None,
) -> UniverseEnrichment | None:
    """Pre-fetch snapshots + news for strategies with a known symbol universe.

    Returns None when there's no universe to show: no allowlist, one too large,
    a prediction-only strategy, or nothing came back. Raises when every fetch
    failed, so the caller marks the section unavailable. Market-data clients
    are optionally provided by the caller via the ``market_data`` mapping;
    otherwise built from the registry and closed on exit.
    """
    allowed = risk_limits.allowed_symbols
    if not allowed or len(allowed) > _MAX_ENRICHMENT_SYMBOLS:
        return None

    # Skip prediction-only strategies — the prediction-broker discovery surface
    # doesn't expose a snapshot API equivalent to equity market data.
    market_types = strategy.market_types
    if market_types == frozenset({MarketType.PREDICTION}):
        return None

    symbols = list(allowed)
    # Group allowlist symbols by market — supports any MarketType cleanly.
    symbols_by_market: dict[MarketType, list[str]] = {}
    for sym in symbols:
        mt = classify_symbol(sym)
        if mt is None or mt == MarketType.PREDICTION:
            continue
        symbols_by_market.setdefault(mt, []).append(sym)

    log = logger.bind(strategy=strategy.name)
    async with market_data_clients(settings, symbols_by_market, market_data) as md:
        snapshot_calls = {
            mt: md[mt].get_snapshots(mt_symbols)
            for mt, mt_symbols in symbols_by_market.items()
            if mt in md
        }
        # News: stocks/crypto only — options market-data has no news endpoint.
        # Filter symbols per-market so OCC strings don't leak to stocks-news.
        news_calls = {
            mt: md[mt].get_news(symbols=symbols_by_market[mt], limit=5)
            for mt in (MarketType.STOCKS, MarketType.CRYPTO)
            if mt in md and mt in symbols_by_market
        }
        snapshot_results, news_results = await asyncio.gather(
            gather_by_key(snapshot_calls), gather_by_key(news_calls)
        )
        all_results = [*snapshot_results.values(), *news_results.values()]
        if (failure := _total_failure(all_results)) is not None:
            raise failure

        def partial(_: MarketType, error: BaseException) -> None:
            log.debug("universe_enrichment_partial_failure", error=error_text(error))

        snapshots = [s for r in _successes(snapshot_results, partial).values() for s in r]
        news = [a for r in _successes(news_results, partial).values() for a in r]
        if not snapshots and not news:
            return None

        log.debug("universe_enrichment_fetched", symbols=len(snapshots), news=len(news))
        return UniverseEnrichment(snapshots=snapshots, news=news)

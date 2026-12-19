"""Alpaca market-data HTTP client + helpers shared by stock and crypto feeds.

``BaseMarketDataClient`` is the concrete implementation against Alpaca's
``data.alpaca.markets`` REST API.  It's parameterised by ``MarketDataPaths``
so the equity and crypto adapters (``MarketDataClient`` /
``CryptoMarketDataClient``) can share the same request/parse pipeline.

The abstract contract every market-data feed implements lives in
``printer.trading.market_data`` as ``MarketDataProtocol``.  This
file is the Alpaca-specific underpinning; callers outside
``brokers/alpaca/`` should depend on the protocol, not this class.

Live read-only probe: ``uv run s probe_clients``.
"""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from functools import partial
from itertools import batched
from typing import Any

import httpx
import structlog

from printer.brokers.alpaca.client import AlpacaAPIError, auth_headers
from printer.config import Settings
from printer.support.retry import AsyncHttpClient, is_retryable_broker, retry_async
from printer.support.types import OptionType
from printer.support.utils import gather_or_cancel, opt_decimal, parse_occ, to_decimal
from printer.trading.market_data import is_intraday
from printer.trading.models import (
    ActiveStock,
    Bar,
    MarketMover,
    MarketSnapshot,
    NewsArticle,
    OptionSnapshot,
    Quote,
)

logger = structlog.get_logger()


# Alpaca's news endpoint enforces a per-request cap of 50; ``get_news`` clamps
# the per-page request size and lets ``fetch_all_pages`` paginate to the total.
_NEWS_PER_PAGE_MAX = 50

# Alpaca's largest page for the bars endpoint.
_BARS_PAGE_MAX = 10_000
# Symbols per grouped (daily and longer) request, and intraday symbols in flight at once.
# A grouped fetch reads its whole window, and grouped intraday pages hold only a few
# hundred bars, so intraday bars are fetched per symbol, newest-first, up to the limit.
_MULTI_BARS_GROUP = 10


# ── JSON parsers (Alpaca market-data shapes) ─────────────────────────────────


def parse_quote(symbol: str, data: dict[str, Any]) -> Quote:
    """Convert an Alpaca quote JSON dict to our domain model.

    Market data API uses abbreviated keys: bp, ap, bs, as, t.
    """
    return Quote(
        symbol=symbol,
        bid_price=to_decimal(data["bp"]),
        ask_price=to_decimal(data["ap"]),
        bid_size=to_decimal(data["bs"]),
        ask_size=to_decimal(data["as"]),
        timestamp=data.get("t"),
    )


def parse_bar(symbol: str, data: dict[str, Any]) -> Bar:
    """Convert an Alpaca bar JSON dict to our domain model.

    Market data API uses abbreviated keys: t, o, h, l, c, v, vw.
    """
    return Bar(
        symbol=symbol,
        timestamp=data["t"],
        open=to_decimal(data["o"]),
        high=to_decimal(data["h"]),
        low=to_decimal(data["l"]),
        close=to_decimal(data["c"]),
        volume=to_decimal(data["v"]),
        vwap=opt_decimal(data.get("vw")),
    )


def _snapshot_kwargs(symbol: str, data: dict[str, Any]) -> dict[str, Any]:
    """Extract the flat MarketSnapshot fields from an Alpaca snapshot dict.

    Shared by ``parse_snapshot`` and ``parse_option_snapshot`` — avoids the
    wasteful round-trip of building a MarketSnapshot just to dump it again.
    """
    kwargs: dict[str, Any] = {"symbol": symbol}
    trade = data.get("latestTrade")
    if trade:
        kwargs["latest_trade_price"] = to_decimal(trade["p"])
        kwargs["latest_trade_size"] = to_decimal(trade["s"])
        kwargs["latest_trade_timestamp"] = trade.get("t")
    quote = data.get("latestQuote")
    if quote:
        kwargs["bid_price"] = to_decimal(quote["bp"])
        kwargs["ask_price"] = to_decimal(quote["ap"])
        kwargs["bid_size"] = to_decimal(quote["bs"])
        kwargs["ask_size"] = to_decimal(quote["as"])
        kwargs["latest_quote_timestamp"] = quote.get("t")
    if data.get("minuteBar"):
        kwargs["minute_bar"] = parse_bar(symbol, data["minuteBar"])
    if data.get("dailyBar"):
        kwargs["daily_bar"] = parse_bar(symbol, data["dailyBar"])
    if data.get("prevDailyBar"):
        kwargs["previous_daily_bar"] = parse_bar(symbol, data["prevDailyBar"])
    return kwargs


def parse_snapshot(symbol: str, data: dict[str, Any]) -> MarketSnapshot:
    """Convert an Alpaca snapshot JSON dict to our flattened domain model.

    Snapshot nests latestTrade, latestQuote, minuteBar, dailyBar, prevDailyBar.
    """
    return MarketSnapshot(**_snapshot_kwargs(symbol, data))


def parse_option_snapshot(symbol: str, data: dict[str, Any]) -> OptionSnapshot:
    """Convert an Alpaca options snapshot dict into an ``OptionSnapshot``.

    Pulls the standard latest-trade/quote/bars fields via the shared
    ``_snapshot_kwargs`` helper (no double-validation), then enriches with
    parsed OCC contract metadata and Greeks/IV.  Greeks come back under a
    nested ``greeks`` object (lowercase keys); IV is top-level and camelCase
    (``impliedVolatility``) like the other snapshot keys.
    """
    underlying, expiry, option_type, strike = parse_occ(symbol)
    greeks = data.get("greeks") or {}
    return OptionSnapshot(
        **_snapshot_kwargs(symbol, data),
        underlying=underlying,
        expiry=expiry,
        option_type=option_type,
        strike=strike,
        delta=opt_decimal(greeks.get("delta")),
        gamma=opt_decimal(greeks.get("gamma")),
        theta=opt_decimal(greeks.get("theta")),
        vega=opt_decimal(greeks.get("vega")),
        implied_volatility=opt_decimal(data.get("impliedVolatility")),
    )


def parse_news(data: dict[str, Any]) -> NewsArticle:
    """Convert an Alpaca news article JSON dict to our domain model."""
    return NewsArticle(
        id=data["id"],
        headline=data["headline"],
        source=data["source"],
        url=data.get("url"),
        summary=data.get("summary", ""),
        created_at=data["created_at"],
        updated_at=data["updated_at"],
        symbols=data.get("symbols") or [],
        author=data.get("author") or "",
        content=data.get("content"),
    )


_TIMEFRAME_MAP: dict[str, str] = {
    "1min": "1Min",
    "1minute": "1Min",
    "5min": "5Min",
    "5minute": "5Min",
    "15min": "15Min",
    "15minute": "15Min",
    "30min": "30Min",
    "30minute": "30Min",
    "1hour": "1Hour",
    "1h": "1Hour",
    "1day": "1Day",
    "1d": "1Day",
    "day": "1Day",
    "1week": "1Week",
    "1w": "1Week",
    "week": "1Week",
    "1month": "1Month",
    "month": "1Month",
}


def parse_timeframe(tf: str) -> str:
    """Parse a timeframe string into Alpaca API format.

    Accepted formats: 1min, 1minute, 5min, 15min, 30min, 1hour, 1h,
    1day, 1d, day, 1week, 1w, week, 1month, month. Case-insensitive.
    """
    result = _TIMEFRAME_MAP.get(tf.lower())
    if result is None:
        msg = f"Unknown timeframe: {tf!r}. Valid: {list(_TIMEFRAME_MAP.keys())}"
        raise ValueError(msg)
    return result


def check_data_response(response: httpx.Response) -> dict[str, Any]:
    """Check an Alpaca data API response and return parsed JSON."""
    if response.status_code >= 400:
        raise AlpacaAPIError(response.status_code, response.text)
    return response.json()  # type: ignore[no-any-return]


async def fetch_all_pages(
    http: httpx.AsyncClient,
    path: str,
    params: dict[str, Any],
    data_key: str,
    *,
    max_items: int | None = None,
) -> list[dict[str, Any]]:
    """Fetch pages of a paginated Alpaca data endpoint.

    Alpaca market data endpoints use cursor-based pagination via ``next_page_token``.
    This helper accumulates results from all pages under the given ``data_key``.

    When *max_items* is set the per-page ``limit`` is adjusted downward as items
    accumulate so we never request more than needed (matching alpaca-py behaviour).
    """
    all_items: list[dict[str, Any]] = []
    page_params = dict(params)  # copy to avoid mutating caller's dict
    original_limit = int(params["limit"]) if "limit" in params else None

    while True:
        # Adjust per-page limit so we only ask for what we still need.
        if max_items is not None:
            remaining = max_items - len(all_items)
            if remaining <= 0:
                break
            if original_limit is not None:
                page_params["limit"] = min(remaining, original_limit)

        data = await _fetch_page(http, path, page_params)
        items = data.get(data_key, [])
        if isinstance(items, dict):
            # Bars come as {SYMBOL: [bar, ...]} — flatten per-symbol lists
            for symbol_bars in items.values():
                all_items.extend(symbol_bars)
        else:
            all_items.extend(items)
        if max_items is not None and len(all_items) >= max_items:
            break
        token = data.get("next_page_token")
        if not token:
            break
        page_params["page_token"] = token
    if max_items is not None:
        all_items = all_items[:max_items]
    return all_items


async def fetch_grouped_pages(
    http: httpx.AsyncClient,
    path: str,
    params: dict[str, Any],
    data_key: str,
) -> dict[str, list[dict[str, Any]]]:
    """Fetch every page of a multi-symbol endpoint, merging each symbol's items across pages."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    page_params = params
    while True:
        data = await _fetch_page(http, path, page_params)
        for symbol, items in (data.get(data_key) or {}).items():
            grouped.setdefault(symbol, []).extend(items)
        token = data.get("next_page_token")
        if not token:
            return grouped
        page_params = {**params, "page_token": token}


async def _fetch_page(http: httpx.AsyncClient, path: str, params: dict[str, Any]) -> dict[str, Any]:
    """GET one page of a paginated data endpoint, retrying transient errors."""

    async def _request() -> dict[str, Any]:
        return check_data_response(await http.get(path, params=params))

    return await retry_async(
        _request,
        is_retryable=is_retryable_broker,
        event_name="paginated_fetch_retry",
    )


@dataclass(frozen=True)
class MarketDataPaths:
    """URL paths for the three shared market data endpoints."""

    quotes_latest: str
    bars: str
    snapshots: str


EQUITY_PATHS = MarketDataPaths(
    quotes_latest="/v2/stocks/quotes/latest",
    bars="/v2/stocks/bars",
    snapshots="/v2/stocks/snapshots",
)

CRYPTO_PATHS = MarketDataPaths(
    quotes_latest="/v1beta3/crypto/us/latest/quotes",
    bars="/v1beta3/crypto/us/bars",
    snapshots="/v1beta3/crypto/us/snapshots",
)

# Alpaca options market data uses /v1beta1/options/* paths.  The chain endpoint
# is per-underlying (/snapshots/{underlying}) and lives in OptionsMarketDataClient
# directly; the multi-symbol snapshot endpoint shares the base class shape.
OPTIONS_PATHS = MarketDataPaths(
    quotes_latest="/v1beta1/options/quotes/latest",
    bars="/v1beta1/options/bars",
    snapshots="/v1beta1/options/snapshots",
)


class BaseMarketDataClient(AsyncHttpClient):
    """Shared implementation for Alpaca equity, crypto, and options market data clients.

    Snapshot parsing is parameterised via ``snapshot_parser`` so options can
    plug in ``parse_option_snapshot`` (which adds Greeks and parsed contract
    metadata) without overriding ``get_snapshot``/``get_snapshots``.
    """

    def __init__(
        self,
        settings: Settings,
        *,
        paths: MarketDataPaths,
        component: str,
        snapshot_parser: Callable[[str, dict[str, Any]], MarketSnapshot] = parse_snapshot,
    ) -> None:
        self._http = httpx.AsyncClient(
            base_url="https://data.alpaca.markets",
            headers=auth_headers(settings),
            timeout=30.0,
        )
        self._paths = paths
        self._component = component
        self._log = logger.bind(component=component)
        self._snapshot_parser = snapshot_parser

    async def _get(self, path: str, **kwargs: Any) -> dict[str, Any]:
        """GET with retry on transient errors.

        Returns parsed JSON. Status-code errors are raised *inside* the retry
        loop so that 429/503/504 responses are retried automatically.
        """

        async def _request() -> dict[str, Any]:
            response = await self._http.get(path, **kwargs)
            return check_data_response(response)

        return await retry_async(
            _request,
            is_retryable=is_retryable_broker,
            event_name=f"{self._component}_retry",
        )

    def _stock_feed(self) -> str | None:
        """Market-data feed to use for stock requests, or ``None`` for the account default.

        Base/crypto/options return ``None`` (those venues take no ``feed`` param).
        The equity client overrides this to select the overnight feed in-window.
        """
        return None

    def _on_feed_unentitled(self, feed: str) -> str | None:
        """A feed returned 403 (not entitled). Return the next feed to try, or ``None``
        for the account default. Base gives up immediately."""
        return None

    async def _market_get(self, path: str, params: dict[str, Any]) -> dict[str, Any]:
        """GET a market-data endpoint with stock-feed selection + 403 entitlement fallback.

        ``_stock_feed`` is ``None`` for crypto/options and daytime stock requests
        (a plain pass-through); in the overnight window the equity client resolves a
        feed and downgrades it on a 403 (boats -> overnight -> account default).
        """
        feed = self._stock_feed()
        while True:
            request_params = dict(params)
            if feed is not None:
                request_params["feed"] = feed
            try:
                return await self._get(path, params=request_params)
            except AlpacaAPIError as e:
                if feed is None or e.status_code != 403:
                    raise
                feed = self._on_feed_unentitled(feed)

    async def get_latest_quote(self, symbol: str) -> Quote:
        data = await self._market_get(self._paths.quotes_latest, {"symbols": symbol})
        quotes = data.get("quotes", {})
        if symbol not in quotes:
            msg = f"No quote data for {symbol}"
            raise ValueError(msg)
        return parse_quote(symbol, quotes[symbol])

    async def get_latest_quotes(self, symbols: list[str]) -> list[Quote]:
        data = await self._market_get(self._paths.quotes_latest, {"symbols": ",".join(symbols)})
        quotes = data.get("quotes", {})
        missing = [s for s in symbols if s not in quotes]
        if missing:
            self._log.warning("quotes_missing_symbols", missing=missing)
        return [parse_quote(s, quotes[s]) for s in symbols if s in quotes]

    async def get_bars(
        self,
        symbol: str,
        timeframe: str = "1Day",
        start: datetime | None = None,
        end: datetime | None = None,
        limit: int = 30,
    ) -> list[Bar]:
        params = self._bars_params(symbol, timeframe, start, end, limit)
        # Fetch newest bars first so the limit doesn't cut off recent data.
        # Without this, crypto (which trades every day) and intraday bars
        # overshoot the limit in the padded lookback window, silently
        # dropping the most recent bars.
        params["sort"] = "desc"
        raw_bars = await self._fetch_bars(
            params,
            lambda p: fetch_all_pages(self._http, self._paths.bars, p, "bars", max_items=limit),
        )
        bars = [parse_bar(symbol, b) for b in raw_bars]
        bars.reverse()  # Restore chronological (ascending) order
        return bars

    async def get_multi_bars(
        self,
        symbols: list[str],
        timeframe: str = "1Day",
        start: datetime | None = None,
        end: datetime | None = None,
        limit: int = 30,
    ) -> dict[str, list[Bar]]:
        """The newest *limit* bars per symbol in chronological order; symbols with
        no bars in the window are absent."""
        if is_intraday(parse_timeframe(timeframe)):
            per_symbol = await gather_or_cancel(
                [partial(self.get_bars, s, timeframe, start, end, limit) for s in symbols],
                limit=_MULTI_BARS_GROUP,
            )
            return {s: bars for s, bars in zip(symbols, per_symbol, strict=True) if bars}
        # Alpaca's limit caps a page across all symbols, not each symbol, so fetch
        # the whole window ascending at the page maximum and keep each tail.
        groups = await gather_or_cancel(
            [
                partial(
                    self._fetch_bars,
                    self._bars_params(",".join(group), timeframe, start, end, _BARS_PAGE_MAX),
                    lambda p: fetch_grouped_pages(self._http, self._paths.bars, p, "bars"),
                )
                for group in batched(symbols, _MULTI_BARS_GROUP, strict=False)
            ]
        )
        return {
            s: [parse_bar(s, b) for b in raw[-limit:]]
            for grouped in groups
            for s, raw in grouped.items()
            if raw
        }

    def _bars_params(
        self,
        symbols: str,
        timeframe: str,
        start: datetime | None,
        end: datetime | None,
        limit: int,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {
            "symbols": symbols,
            "timeframe": parse_timeframe(timeframe),
            "limit": limit,
        }
        if start is not None:
            params["start"] = start.isoformat()
        if end is not None:
            params["end"] = end.isoformat()
        return params

    async def _fetch_bars[T](
        self, params: dict[str, Any], fetch: Callable[[dict[str, Any]], Awaitable[T]]
    ) -> T:
        """Run a bars fetch. The equity client adds its SIP-to-IEX fallback."""
        return await fetch(params)

    async def get_snapshot(self, symbol: str) -> MarketSnapshot:
        """Get real-time snapshot for a single symbol."""
        # Snapshots stay on the account-default feed (SIP), not the overnight feed: the
        # overnight feed returns a days-stale last trade for names that don't trade
        # overnight, which would silently corrupt position marks. Live overnight pricing
        # comes from get_latest_quote (carries a timestamp the watcher/agent can see).
        data = await self._get(self._paths.snapshots, params={"symbols": symbol})
        # Crypto/options endpoints wrap results in "snapshots" key; stock endpoint does not.
        if "snapshots" in data and symbol not in data:
            data = data["snapshots"]
        if symbol not in data:
            msg = f"No snapshot data for {symbol}"
            raise ValueError(msg)
        return self._snapshot_parser(symbol, data[symbol])

    async def get_snapshots(self, symbols: list[str]) -> list[MarketSnapshot]:
        """Get real-time snapshots for multiple symbols."""
        # Account-default feed (SIP), not overnight — see get_snapshot for why.
        data = await self._get(self._paths.snapshots, params={"symbols": ",".join(symbols)})
        # Crypto/options endpoints wrap results in "snapshots" key; stock endpoint does not.
        if "snapshots" in data and not any(s in data for s in symbols):
            data = data["snapshots"]
        missing = [s for s in symbols if s not in data]
        if missing:
            self._log.warning("snapshots_missing_symbols", missing=missing)
        return [self._snapshot_parser(s, data[s]) for s in symbols if s in data]

    async def get_news(
        self,
        symbols: list[str] | None = None,
        limit: int = 10,
        include_content: bool = False,
        start: datetime | None = None,
        end: datetime | None = None,
        exclude_contentless: bool = False,
    ) -> list[NewsArticle]:
        """Get recent news articles, optionally filtered by symbols and time range.

        ``include_content`` only adds bodies: headline-only items (wire flashes
        of EPS, guidance, deals, PT changes) stay unless ``exclude_contentless``,
        because Alpaca backfills the excluded slots with *older* articles.
        """
        # Alpaca caps each request at 50 articles; ``fetch_all_pages`` walks
        # pagination so ``limit`` is the total cap, not the per-request size.
        params: dict[str, Any] = {
            "limit": min(limit, _NEWS_PER_PAGE_MAX),
            "include_content": str(include_content).lower(),
            "exclude_contentless": str(exclude_contentless).lower(),
            # Newest-first explicit: when the stream's window fetch hits its
            # limit, it is the oldest part of the window that goes unread.
            "sort": "desc",
        }
        if symbols:
            params["symbols"] = ",".join(symbols)
        if start is not None:
            params["start"] = start.isoformat()
        if end is not None:
            params["end"] = end.isoformat()
        articles = await fetch_all_pages(
            self._http, "/v1beta1/news", params, "news", max_items=limit
        )
        return [parse_news(a) for a in articles]

    async def get_market_movers(self, top: int = 10) -> dict[str, list[MarketMover]]:
        """Top gainers/losers — stocks only. Overridden by ``MarketDataClient``."""
        msg = f"{type(self).__name__} does not support get_market_movers"
        raise NotImplementedError(msg)

    async def get_most_actives(self, top: int = 10) -> list[ActiveStock]:
        """Most-active stocks by volume — stocks only. Overridden by ``MarketDataClient``."""
        msg = f"{type(self).__name__} does not support get_most_actives"
        raise NotImplementedError(msg)

    async def get_chain(
        self,
        underlying: str,
        *,
        expiration_date: str | None = None,
        option_type: OptionType | None = None,
        strike_min: Decimal | None = None,
        strike_max: Decimal | None = None,
        limit: int = 100,
    ) -> list[OptionSnapshot]:
        """Options chain — overridden by ``OptionsMarketDataClient``."""
        msg = f"{self.__class__.__name__} does not support get_chain"
        raise NotImplementedError(msg)

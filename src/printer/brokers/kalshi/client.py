"""Thin HTTP client for the Kalshi Trade API v2.

Uses httpx and ``KalshiAuth`` for RSA request signing. On the simulated paper venue it
reads the live exchange's public data and holds no ``KalshiAuth``, so it can't sign.
Parses JSON responses directly into domain models, taking prices from the API's
``_dollars`` fields.

API docs: https://docs.kalshi.com/api-reference
Live read-only probe: ``uv run s probe_clients``
"""

import contextlib
import json
import time
from collections.abc import Callable
from datetime import datetime
from decimal import Decimal
from email.utils import parsedate_to_datetime
from typing import Any, Literal

import httpx
import structlog
from pydantic import BaseModel, ValidationError

from printer.brokers.kalshi.auth import KalshiAuth
from printer.config import Settings
from printer.support.retry import AsyncHttpClient, BrokerAPIError, is_retryable_broker, retry_async
from printer.support.types import KalshiVenue
from printer.support.utils import ONE, ZERO, opt_decimal, safe_decimal, to_decimal
from printer.trading.models import UtcDatetime
from printer.trading.prediction import (
    Balance,
    Candlestick,
    ContractAction,
    ContractOrder,
    ContractOrderRequest,
    ContractOrderStatus,
    ContractOrderType,
    ContractPosition,
    ContractSide,
    ContractTimeInForce,
    Event,
    Fill,
    Market,
    MarketDetail,
    MarketMatch,
    Orderbook,
    PriceBand,
    Series,
    Settlement,
    Trade,
    contract_price_str,
    kalshi_cents,
)

logger = structlog.get_logger()

_DEMO_HOST = "https://demo-api.kalshi.co/trade-api/v2"
_PROD_HOST = "https://api.elections.kalshi.com/trade-api/v2"
_DEMO_SEARCH_HOST = "https://demo-api.kalshi.co"
_PROD_SEARCH_HOST = "https://api.elections.kalshi.com"
MAX_PAGE_LIMIT = 1000  # Largest page Kalshi's market and position lists take


class KalshiAPIError(BrokerAPIError):
    """Error from the Kalshi REST API; ``remedy`` is an agent-facing next step, when known."""

    def __init__(self, status_code: int, body: str, *, remedy: str = "") -> None:
        self.remedy = remedy
        super().__init__(status_code, f"Kalshi API error {status_code}: {body}", body=body)

    def error_code(self) -> str:
        """Extract the error code from a Kalshi JSON error response."""
        with contextlib.suppress(Exception):
            return json.loads(self.body).get("error", {}).get("code", "")  # type: ignore[no-any-return]
        return ""

    def is_transient_rejection(self) -> bool:
        """Refused before Kalshi acted on the request, in a way a retry clears, and not
        about the keys: an auth timestamp that expired in transit (network latency,
        or this host's clock), or a CloudFront block, which returns HTML where a real
        Kalshi 403 has a JSON error code."""
        code = self.error_code()
        return code == "header_timestamp_expired" or (self.status_code == 403 and not code)


class HistoricalCutoff(BaseModel):
    """Kalshi's archive boundary: older records are served only by ``/historical/*``.

    Markets that settled before ``market_settled_ts`` and trades created before
    ``trades_created_ts`` live in the archive. The live endpoints keep some
    of them for a while after the boundary passes them, so the two overlap.
    """

    market_settled_ts: UtcDatetime
    trades_created_ts: UtcDatetime


class _IndexStatus(BaseModel):
    """Whether one exchange index is trading."""

    exchange_index: int
    trading_active: bool


class ExchangeStatus(BaseModel):
    """Whether the exchange is trading; the top-level flag is index 0's."""

    trading_active: bool
    exchange_index_statuses: list[_IndexStatus] = []

    def trading_on(self, exchange_index: int | None) -> bool:
        """Whether *exchange_index* is trading; index 0's answer for one not listed."""
        for status in self.exchange_index_statuses:
            if status.exchange_index == exchange_index:
                return status.trading_active
        return self.trading_active


def _is_retryable_kalshi(e: Exception) -> bool:
    """Retryable check for Kalshi: the broker check, plus Kalshi's transient
    rejections (an expired auth timestamp, which a retry signs afresh, and a
    CloudFront block)."""
    if is_retryable_broker(e):
        return True
    return isinstance(e, KalshiAPIError) and e.is_transient_rejection()


def _is_retryable_kalshi_mutation(e: Exception) -> bool:
    """Mutation-safe retryable check — only rejections issued before the order
    reaches the matching engine: rate limits (429), expired auth timestamps,
    and CloudFront blocks. Never generic 5xx/timeouts (the order may have
    been accepted)."""
    if not isinstance(e, KalshiAPIError):
        return False
    return e.status_code == 429 or e.is_transient_rejection()


_KALSHI_TIF_MAP: dict[ContractTimeInForce, str] = {
    ContractTimeInForce.GTC: "good_till_canceled",
    ContractTimeInForce.IOC: "immediate_or_cancel",
    ContractTimeInForce.FOK: "fill_or_kill",
}


def _is_bid(action: ContractAction, side: ContractSide) -> bool:
    """Whether the order rests on the bid (buy-YES) side of the Kalshi V2 book.

    V2 orders trade a single YES-leg book: bid = buy YES, ask = sell YES, with
    `price` always the YES-equivalent value. Our buy/sell x yes/no collapses onto
    it as: buy yes / sell no -> bid; sell yes / buy no -> ask.
    """
    return (action == ContractAction.BUY) == (side == ContractSide.YES)


def _v2_book_side(action: ContractAction, side: ContractSide) -> str:
    return "bid" if _is_bid(action, side) else "ask"


def order_from_v2_receipt(request: ContractOrderRequest, data: dict[str, Any]) -> ContractOrder:
    """Build a ContractOrder from the request plus the V2 create receipt.

    The V2 create response is a minimal receipt — order_id, client_order_id,
    fill_count, remaining_count, ts_ms, and average_fill_price/average_fee_paid
    only when fill_count > 0. It does not echo ticker/side/status/price, so those
    come from the request. Fill economics are recorded synchronously only when the
    receipt prices them; otherwise reconciliation recovers the fill from the
    (still-supported) read endpoints next pass.
    """
    filled = safe_decimal(data.get("fill_count"))
    remaining = opt_decimal(data.get("remaining_count"))
    remaining = request.count - filled if remaining is None else remaining
    avg_yes_raw = data.get("average_fill_price")
    priced_fill = filled > 0 and avg_yes_raw is not None
    # Done at the receipt: an IOC/FOK never rests, and an order with nothing
    # remaining filled whole or had the rest canceled on placement (self-trade
    # prevention).
    done = request.tif in {ContractTimeInForce.IOC, ContractTimeInForce.FOK} or remaining <= 0
    if filled > 0 and not priced_fill:
        # Fill reported but unpriced — stay non-terminal so pending-order
        # reconciliation recovers the fill economics from the read endpoint
        # (a terminal status here would freeze the order with zero fills).
        status = ContractOrderStatus.RESTING
    elif not done:
        status = ContractOrderStatus.RESTING
    elif filled >= request.count:
        status = ContractOrderStatus.EXECUTED
    else:
        status = ContractOrderStatus.CANCELED

    bid = _is_bid(request.action, request.side)
    taker_fill_cost = ZERO
    taker_fees = ZERO
    if priced_fill:
        avg_yes = safe_decimal(avg_yes_raw)
        # Fill costs are in the acquired contract's dollars, as on reads.
        per_contract = avg_yes if bid else ONE - avg_yes
        taker_fill_cost = per_contract * filled
        avg_fee = data.get("average_fee_paid")
        if avg_fee is not None:
            taker_fees = safe_decimal(avg_fee) * filled

    return ContractOrder(
        order_id=str(data.get("order_id", "")),
        ticker=request.ticker,
        action=request.action,
        side=request.side,
        outcome_side=ContractSide.YES if bid else ContractSide.NO,
        type=ContractOrderType.LIMIT,
        status=status,
        yes_price=request.yes_price,
        no_price=ONE - request.yes_price,
        count=request.count,
        remaining_count=remaining,
        filled_count=filled if priced_fill else ZERO,
        taker_fill_cost=taker_fill_cost,
        taker_fees=taker_fees,
        client_order_id=data.get("client_order_id") or request.client_order_id,
    )


# ── Parsers for models that need non-trivial field derivation ──────────


def _parse_price_grid(data: dict[str, Any]) -> list[PriceBand]:
    """The price grid in a single market's response."""
    bands = data.get("market", data).get("price_ranges") or []
    return [PriceBand.model_validate(b) for b in bands]


def _parse_orderbook(ticker: str, data: dict[str, Any]) -> Orderbook:
    """Parse an order book response."""
    # Prefer orderbook_fp (fixed-point counts) over deprecated orderbook
    ob = data.get("orderbook_fp") or data.get("orderbook")
    if ob is None:
        msg = f"No orderbook data in response for {ticker}"
        raise ValueError(msg)
    yes_raw = ob.get("yes_dollars") or []
    no_raw = ob.get("no_dollars") or []
    yes_bids = [(to_decimal(level[0]), to_decimal(level[1])) for level in yes_raw]
    no_bids = [(to_decimal(level[0]), to_decimal(level[1])) for level in no_raw]
    # Kalshi returns levels ascending by price; surface best-first (highest bid).
    yes_bids.sort(key=lambda level: level[0], reverse=True)
    no_bids.sort(key=lambda level: level[0], reverse=True)
    return Orderbook(ticker=ticker, yes_bids=yes_bids, no_bids=no_bids)


def _parse_candlestick(ticker: str, d: dict[str, Any]) -> Candlestick:
    """Parse a candlestick (needs extra ticker param + nested price dict)."""
    price = d.get("price", {}) or {}
    return Candlestick(
        ticker=ticker,
        end_period_ts=int(d.get("end_period_ts", 0) or 0),
        open=safe_decimal(price.get("open_dollars", "0")),
        high=safe_decimal(price.get("high_dollars", "0")),
        low=safe_decimal(price.get("low_dollars", "0")),
        close=safe_decimal(price.get("close_dollars", "0")),
        volume=safe_decimal(d.get("volume_fp")),
    )


def _search_matches(series_rows: list[dict[str, Any]]) -> list[MarketMatch]:
    """The open markets of v1 search series rows, in order, each ticker once."""
    now = time.time()
    matches: list[MarketMatch] = []
    seen: set[str] = set()
    for series in series_rows:
        for m in series.get("markets") or []:
            match = _search_match(series, m, now)
            if match is not None and match.ticker not in seen:
                seen.add(match.ticker)
                matches.append(match)
    return matches


def _search_match(series: dict[str, Any], m: dict[str, Any], now: float) -> MarketMatch | None:
    """One v1 market row as a match; None once it settled or closed.

    v1 counts both sides of each trade, so volume is halved to match the v2
    ``volume_fp`` other market reads carry.
    """
    yes_bid = safe_decimal(m.get("yes_bid_dollars") or "0")
    yes_ask = safe_decimal(m.get("yes_ask_dollars") or "0")
    close_time: datetime | None = None
    if close_ts := m.get("close_ts"):
        with contextlib.suppress(ValueError, AttributeError):
            close_time = datetime.fromisoformat(close_ts.replace("Z", "+00:00"))
    if m.get("result") or (close_time is not None and close_time.timestamp() < now):
        return None
    event_title = series.get("event_title", "")
    yes_subtitle = m.get("yes_subtitle", "")
    return MarketMatch(
        ticker=m.get("ticker", ""),
        event_ticker=series.get("event_ticker", ""),
        series_ticker=series.get("series_ticker") or "",
        title=f"{event_title} — {yes_subtitle}" if yes_subtitle else event_title,
        category=series.get("category") or "",
        volume=safe_decimal(m.get("volume") or "0") / 2,
        yes_bid=yes_bid,
        yes_ask=yes_ask,
        implied_probability=((yes_bid + yes_ask) / 2).quantize(Decimal("0.01")),
        close_time=close_time,
    )


# ── Client ────────────────────────────────────────────────────────────────


class KalshiClient(AsyncHttpClient):
    """Thin HTTP client for the Kalshi Trade API v2."""

    def __init__(self, settings: Settings) -> None:
        venue = settings.kalshi_venue
        demo = venue is KalshiVenue.DEMO
        self._base_url = _DEMO_HOST if demo else _PROD_HOST
        self._search_host = _DEMO_SEARCH_HOST if demo else _PROD_SEARCH_HOST
        # None on the simulated venue, whatever keys are set: nothing it sends can be signed.
        self._auth: KalshiAuth | None = None
        if venue is not KalshiVenue.SIMULATED:
            self._auth = KalshiAuth(
                settings.kalshi_api_key_id.get_secret_value(),
                settings.kalshi_private_key.get_secret_value(),
            )
        self._http = httpx.AsyncClient(timeout=30.0)
        self._log = logger.bind(component="kalshi_client", paper=settings.is_paper)

    async def _mutation(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Order mutation — retries only pre-acceptance rejections.

        Rapid-fire submissions drew HTTP 429s in prod; those (plus expired
        auth timestamps and CDN blocks) are issued before the order reaches
        the matching engine, so retrying can't double-execute. Timeouts and
        5xx stay non-retried — the order may have been accepted.
        """
        return await retry_async(
            self._request,
            method,
            path,
            params=params,
            json_body=json_body,
            is_retryable=_is_retryable_kalshi_mutation,
            event_name="kalshi_mutation_retry",
            max_attempts=3,
            backoff_base=1.0,
        )

    async def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Make a request to the Kalshi API, returning its JSON body."""
        resp = await self._send(method, path, params=params, json_body=json_body)
        if resp.status_code == 204 or not resp.content:
            return {}
        result: dict[str, Any] = resp.json()
        return result

    async def _send(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
    ) -> httpx.Response:
        """Make a request to the Kalshi API, signed when the client holds keys."""
        url = self._base_url + path
        headers = self._auth.create_auth_headers(method, url) if self._auth else None
        resp = await self._http.request(method, url, headers=headers, params=params, json=json_body)
        if resp.status_code >= 400:
            raise KalshiAPIError(resp.status_code, resp.text)
        return resp

    async def _get(self, path: str, *, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """GET with retry."""
        return await retry_async(
            self._request,
            "GET",
            path,
            params=params,
            is_retryable=_is_retryable_kalshi,
            event_name="kalshi_retry",
        )

    async def _get_pages[T](
        self,
        path: str,
        params: dict[str, Any],
        data_key: str,
        parse: Callable[[dict[str, Any]], T],
        *,
        max_pages: int | None = None,
    ) -> tuple[list[T], str | None]:
        """Paginate a cursor-based Kalshi endpoint.

        Returns ``(items, next_cursor)``.  *max_pages=None* fetches all pages;
        *max_pages=N* stops after *N* pages and returns the cursor to continue.
        """
        params = dict(params)  # copy to avoid mutating caller's dict
        all_items: list[T] = []
        pages = 0
        cursor: str | None = None
        while True:
            data = await self._get(path, params=params)
            all_items.extend(parse(item) for item in (data.get(data_key) or []))
            cursor = data.get("cursor") or None
            pages += 1
            if not cursor or (max_pages is not None and pages >= max_pages):
                break
            params["cursor"] = cursor
        return all_items, cursor

    async def _get_all_pages[T](
        self,
        path: str,
        params: dict[str, Any],
        data_key: str,
        parse: Callable[[dict[str, Any]], T],
    ) -> list[T]:
        """Paginate a cursor-based Kalshi endpoint, accumulating all results."""
        items, _ = await self._get_pages(path, params, data_key, parse)
        return items

    async def _public_get(self, url: str, params: dict[str, Any]) -> dict[str, Any]:
        """Unauthenticated GET (for public/search endpoints)."""
        headers = {"Accept": "application/json", "User-Agent": "printer/1.0"}
        resp = await self._http.get(url, params=params, headers=headers)
        if resp.status_code >= 400:
            raise KalshiAPIError(resp.status_code, resp.text)
        result: dict[str, Any] = resp.json()
        return result

    # ── Market Data ───────────────────────────────────────────────────────

    async def get_events(
        self,
        *,
        series_ticker: str | None = None,
        limit: int = 20,
        cursor: str | None = None,
        max_pages: int = 1,
    ) -> tuple[list[Event], str | None]:
        """Browse events, optionally filtered by series.

        Returns (events, next_cursor).  Pass *next_cursor* back as *cursor*
        to fetch the next page.  Use *max_pages* to auto-paginate.
        """
        params: dict[str, Any] = {"limit": limit}
        if series_ticker:
            params["series_ticker"] = series_ticker
        if cursor:
            params["cursor"] = cursor
        return await self._get_pages(
            "/events", params, "events", Event.model_validate, max_pages=max_pages
        )

    async def get_event(self, event_ticker: str) -> Event:
        """Get a single event by ticker."""
        data = await self._get(f"/events/{event_ticker}")
        return Event.model_validate(data.get("event", data))

    async def get_markets(
        self,
        *,
        event_ticker: str | None = None,
        series_ticker: str | None = None,
        tickers: str | None = None,
        status: str | None = None,
        min_close_ts: int | None = None,
        max_close_ts: int | None = None,
        min_created_ts: int | None = None,
        max_created_ts: int | None = None,
        min_settled_ts: int | None = None,
        mve_filter: Literal["exclude", "only"] | None = None,
        limit: int = 50,
        cursor: str | None = None,
        max_pages: int = 1,
    ) -> tuple[list[Market], str | None]:
        """Browse markets, optionally filtered by event, series, status, or time range.

        Returns (markets, next_cursor).  Pass *next_cursor* back as *cursor*
        to fetch the next page.  Use *max_pages* to auto-paginate.

        Close-time filters combine with any ``status``; ``min_settled_ts`` only
        with ``"settled"``.  ``mve_filter``: ``"exclude"`` drops multivariate
        (parlay) markets, ``"only"`` keeps just them.
        """
        params: dict[str, Any] = {"limit": limit}
        if event_ticker:
            params["event_ticker"] = event_ticker
        if series_ticker:
            params["series_ticker"] = series_ticker
        if tickers:
            params["tickers"] = tickers
        if status:
            params["status"] = status
        if min_close_ts is not None:
            params["min_close_ts"] = min_close_ts
        if max_close_ts is not None:
            params["max_close_ts"] = max_close_ts
        if min_created_ts is not None:
            params["min_created_ts"] = min_created_ts
        if max_created_ts is not None:
            params["max_created_ts"] = max_created_ts
        if min_settled_ts is not None:
            params["min_settled_ts"] = min_settled_ts
        if mve_filter:
            params["mve_filter"] = mve_filter
        if cursor:
            params["cursor"] = cursor
        return await self._get_pages(
            "/markets", params, "markets", Market.model_validate, max_pages=max_pages
        )

    async def get_historical_markets(
        self,
        *,
        tickers: str | None = None,
        event_ticker: str | None = None,
        series_ticker: str | None = None,
        limit: int = 50,
        cursor: str | None = None,
    ) -> tuple[list[Market], str | None]:
        """One page of archived markets, most recently settled first.

        The archive takes a single filter, so the most specific one given
        (tickers, then event, then series) is sent and the rest are dropped.
        """
        params: dict[str, Any] = {"limit": limit}
        if tickers:
            params["tickers"] = tickers
        elif event_ticker:
            params["event_ticker"] = event_ticker
        elif series_ticker:
            params["series_ticker"] = series_ticker
        if cursor:
            params["cursor"] = cursor
        return await self._get_pages(
            "/historical/markets", params, "markets", Market.model_validate, max_pages=1
        )

    async def get_market(self, ticker: str, *, historical: bool = False) -> MarketDetail:
        """Get a single market by ticker; ``historical`` reads it from the archive."""
        data = await self._get(f"{'/historical' if historical else ''}/markets/{ticker}")
        return MarketDetail.model_validate(data.get("market", data))

    async def get_historical_cutoff(self, *, retry: bool = True) -> HistoricalCutoff:
        """Kalshi's current archive boundary; ``retry=False`` makes a single attempt."""
        path = "/historical/cutoff"
        data = await self._get(path) if retry else await self._request("GET", path)
        return HistoricalCutoff.model_validate(data)

    async def get_price_grid(self, ticker: str) -> list[PriceBand]:
        """A market's valid-price grid (``price_ranges``)."""
        return _parse_price_grid(await self._get(f"/markets/{ticker}"))

    async def get_market_and_grid(self, ticker: str) -> tuple[Market, list[PriceBand]]:
        """A market and its valid-price grid, from one read."""
        data = await self._get(f"/markets/{ticker}")
        return Market.model_validate(data.get("market", data)), _parse_price_grid(data)

    async def get_orderbook(self, ticker: str) -> Orderbook:
        """Get order book depth for a market."""
        return _parse_orderbook(ticker, await self._get(f"/markets/{ticker}/orderbook"))

    async def get_orderbook_at(self, ticker: str) -> tuple[Orderbook, datetime]:
        """The order book, and when the exchange answered by its own clock, to the second."""
        resp = await retry_async(
            self._send,
            "GET",
            f"/markets/{ticker}/orderbook",
            is_retryable=_is_retryable_kalshi,
            event_name="kalshi_retry",
        )
        return _parse_orderbook(ticker, resp.json()), parsedate_to_datetime(resp.headers["Date"])

    async def get_exchange_status(self) -> ExchangeStatus:
        """Whether the exchange takes new orders, on each of its indexes."""
        return await retry_async(
            self._read_exchange_status, is_retryable=_is_retryable_kalshi, event_name="kalshi_retry"
        )

    async def _read_exchange_status(self) -> ExchangeStatus:
        try:
            return ExchangeStatus.model_validate(await self._request("GET", "/exchange/status"))
        except KalshiAPIError as e:
            # For part of a pause it answers HTTP 503, with a body that still says so.
            with contextlib.suppress(ValidationError):
                status = ExchangeStatus.model_validate_json(e.body)
                if not status.trading_active:
                    return status
            raise

    async def get_candlesticks(
        self,
        series_ticker: str,
        ticker: str,
        *,
        period_minutes: int = 1440,
        limit: int = 50,
    ) -> list[Candlestick]:
        """Get candlestick price history."""
        now = int(time.time())
        seconds_per_candle = period_minutes * 60
        # 2x buffer to account for non-trading hours/weekends; result trimmed to limit
        start_ts = now - (seconds_per_candle * limit * 2)
        data = await self._get(
            f"/series/{series_ticker}/markets/{ticker}/candlesticks",
            params={
                "start_ts": start_ts,
                "end_ts": now,
                "period_interval": period_minutes,
            },
        )
        candles = data.get("candlesticks") or []
        return [_parse_candlestick(ticker, c) for c in candles[-limit:]]

    async def get_trades(
        self,
        ticker: str,
        *,
        limit: int = 50,
        cursor: str | None = None,
        min_ts: int | None = None,
        max_ts: int | None = None,
        historical: bool = False,
        max_pages: int = 1,
    ) -> tuple[list[Trade], str | None]:
        """Up to *max_pages* pages of market trades (public), newest first;
        ``historical`` reads the archive.

        ``min_ts``/``max_ts`` bound the creation time (Unix seconds). Returns
        (trades, next_cursor); pass *next_cursor* back as *cursor* for the next page.
        """
        params: dict[str, Any] = {"ticker": ticker, "limit": limit}
        if cursor:
            params["cursor"] = cursor
        if min_ts is not None:
            params["min_ts"] = min_ts
        if max_ts is not None:
            params["max_ts"] = max_ts
        path = "/historical/trades" if historical else "/markets/trades"
        return await self._get_pages(
            path, params, "trades", Trade.model_validate, max_pages=max_pages
        )

    # ── Orders ────────────────────────────────────────────────────────────
    # Mutations (create/cancel) use the V2 /portfolio/events/orders endpoints —
    # the legacy /portfolio/orders mutations are deprecated. Reads (get_order/
    # get_orders) stay on /portfolio/orders, which is not deprecated.

    async def submit_order(self, request: ContractOrderRequest) -> ContractOrder:
        """Submit an order — retries pre-acceptance rejections only (see _mutation)."""
        self._log.info(
            "submitting_contract_order",
            ticker=request.ticker,
            action=request.action,
            side=request.side,
            count=request.count,
        )
        body: dict[str, Any] = {
            "ticker": request.ticker,
            "side": _v2_book_side(request.action, request.side),
            "count": f"{request.count:.2f}",
            "price": contract_price_str(request.yes_price),
            "time_in_force": _KALSHI_TIF_MAP[request.tif],
            "self_trade_prevention_type": "taker_at_cross",
        }
        if request.client_order_id:
            body["client_order_id"] = request.client_order_id
        if request.action == ContractAction.SELL and request.tif == ContractTimeInForce.IOC:
            # One YES-leg book: a sale past the account's holding would buy the
            # other contract with the excess. reduce_only (IOC-only) caps it there.
            body["reduce_only"] = True

        data = await self._mutation("POST", "/portfolio/events/orders", json_body=body)
        return order_from_v2_receipt(request, data)

    async def get_order(self, order_id: str) -> ContractOrder:
        """Get a single order by ID."""
        data = await self._get(f"/portfolio/orders/{order_id}")
        return ContractOrder.model_validate(data.get("order", data))

    async def get_orders(
        self,
        *,
        ticker: str | None = None,
        status: str | None = None,
        min_ts: int | None = None,
        max_ts: int | None = None,
    ) -> list[ContractOrder]:
        """Get orders, optionally filtered by ticker, status, and time window.

        ``min_ts``/``max_ts`` are Unix timestamps (seconds).  Use them to bound
        reconciliation to orders placed within a session's lifetime instead of
        paginating the full account history every pass.

        Paginates automatically to fetch all matching orders.
        """
        params: dict[str, Any] = {"limit": 200}  # Largest page the orders list takes
        if ticker:
            params["ticker"] = ticker
        if status:
            params["status"] = status
        if min_ts is not None:
            params["min_ts"] = min_ts
        if max_ts is not None:
            params["max_ts"] = max_ts
        return await self._get_all_pages(
            "/portfolio/orders", params, "orders", ContractOrder.model_validate
        )

    async def cancel_order(self, order_id: str, *, ticker: str) -> Decimal | None:
        """Cancel an order — retries pre-acceptance rejections only (see _mutation).

        A 200 means the matching engine removed the order, and its receipt's
        ``reduced_by`` is the remainder it canceled. A 404 (not open on the market's
        exchange index: filled, canceled or expired) or a receipt that canceled
        nothing says nothing about how the order ended, so those are left for the
        caller's read-back.
        """
        self._log.info("canceling_contract_order", order_id=order_id, ticker=ticker)
        try:
            data = await self._mutation(
                "DELETE",
                f"/portfolio/events/orders/{order_id}",
                params={"market_ticker": ticker},
            )
        except KalshiAPIError as e:
            if e.status_code == 404:
                self._log.info(
                    "cancel_order_gone", order_id=order_id, ticker=ticker, code=e.error_code()
                )
                return None
            raise
        reduced_by = data.get("reduced_by")
        if reduced_by is None:
            raise KalshiAPIError(200, f"cancel receipt without reduced_by: {data}")
        canceled = safe_decimal(reduced_by)
        return canceled if canceled > ZERO else None

    # ── Portfolio ─────────────────────────────────────────────────────────

    async def get_balance(self) -> Balance:
        """Get account balance."""
        data = await self._get("/portfolio/balance")
        return Balance(
            balance=kalshi_cents(data.get("balance", 0)),
            portfolio_value=kalshi_cents(data.get("portfolio_value", 0)),
        )

    async def get_positions(self) -> list[ContractPosition]:
        """Get all contract positions.

        Paginates automatically to fetch all positions.
        """
        params: dict[str, Any] = {"limit": MAX_PAGE_LIMIT}
        return await self._get_all_pages(
            "/portfolio/positions", params, "market_positions", ContractPosition.model_validate
        )

    async def get_fills(
        self,
        *,
        ticker: str | None = None,
        limit: int = 100,
        cursor: str | None = None,
    ) -> tuple[list[Fill], str | None]:
        """Get trade fills, optionally filtered by ticker.

        Returns ``(fills, next_cursor)``.  Single page only — pass *cursor*
        to continue from where a previous call left off.
        """
        params: dict[str, Any] = {"limit": min(limit, 200)}
        if ticker:
            params["ticker"] = ticker
        if cursor:
            params["cursor"] = cursor
        return await self._get_pages(
            "/portfolio/fills", params, "fills", Fill.model_validate, max_pages=1
        )

    async def get_settlements(
        self,
        *,
        ticker: str | None = None,
        event_ticker: str | None = None,
        min_ts: int | None = None,
        max_ts: int | None = None,
        limit: int = 100,
        cursor: str | None = None,
        max_pages: int = 1,
    ) -> tuple[list[Settlement], str | None]:
        """Get settlement history.

        Returns (settlements, next_cursor).  Pass *next_cursor* back as
        *cursor* to fetch the next page.  Use *max_pages* to auto-paginate.
        """
        params: dict[str, Any] = {"limit": limit}
        if ticker:
            params["ticker"] = ticker
        if event_ticker:
            params["event_ticker"] = event_ticker
        if min_ts is not None:
            params["min_ts"] = min_ts
        if max_ts is not None:
            params["max_ts"] = max_ts
        if cursor:
            params["cursor"] = cursor
        return await self._get_pages(
            "/portfolio/settlements",
            params,
            "settlements",
            Settlement.model_validate,
            max_pages=max_pages,
        )

    # ── Series ─────────────────────────────────────────────────────────────

    async def get_series(self, series_ticker: str) -> Series:
        """Get details of a specific market series."""
        data = await self._get(f"/series/{series_ticker}")
        return Series.model_validate(data.get("series", data))

    async def get_series_tickers(self, category: str) -> list[str]:
        """Tickers of every series in ``category`` (case-sensitive), in one response."""
        data = await self._get("/series", params={"category": category})
        return [s["ticker"] for s in data.get("series") or []]

    async def search_markets(self, query: str) -> list[MarketMatch]:
        """Open markets of the series Kalshi's v1 fuzzy search (public, no auth) matches.

        Series come in querymatch order, most relevant first; see ``_search_matches``.
        """
        # Pagination is broken on v1 search (every page returns the same
        # results), so we only fetch one page.  The querymatch ordering puts
        # the most relevant series first, which is what we want.
        data: dict[str, Any] = await retry_async(
            self._public_get,
            f"{self._search_host}/v1/search/series",
            {
                "query": query,
                "order_by": "querymatch",
                "fuzzy_threshold": 4,
                "page_size": 100,
                "page_number": 1,
            },
            is_retryable=is_retryable_broker,
            event_name="kalshi_search_retry",
        )
        return _search_matches(data.get("current_page") or [])

    async def get_tags_by_categories(self) -> dict[str, list[str]]:
        """Get category → tags mapping for prediction market discovery."""
        data = await self._get("/search/tags_by_categories")
        # Some categories arrive with a null tag list — coerce so the
        # dict[str, list[str]] contract holds.
        raw: dict[str, list[str] | None] = data.get("tags_by_categories", {})
        return {category: tags or [] for category, tags in raw.items()}

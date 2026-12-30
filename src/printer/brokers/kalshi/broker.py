"""KalshiBroker — adapter implementing the PredictionBroker protocol over KalshiClient.

The HTTP client handles transport (RSA auth, retry, pagination, JSON parsing).
This adapter owns policy that isn't transport: error classification, symbol
routing, and agent-visible annex text.  External callers depend on the
``PredictionBroker`` protocol; the HTTP client is a private implementation detail.
"""

from __future__ import annotations

import asyncio
from collections import defaultdict
from collections.abc import AsyncGenerator, Awaitable, Callable, Sequence
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from itertools import batched
from typing import Any

import structlog

from printer.brokers.kalshi.client import (
    MAX_PAGE_LIMIT,
    HistoricalCutoff,
    KalshiAPIError,
    KalshiClient,
)
from printer.brokers.kalshi.enrichment import enrich_contract_positions
from printer.brokers.names import BrokerName
from printer.config import Settings
from printer.core.virtual_book import BrokerOrderInfo
from printer.support.retry import TRANSIENT_NETWORK_ERRORS
from printer.support.types import MarketType
from printer.support.utils import ZERO, error_text, symbols_list
from printer.trading.models import Execution, OrderSide, Position
from printer.trading.prediction import (
    Balance,
    Candlestick,
    ContractAction,
    ContractOrder,
    ContractOrderRequest,
    ContractOrderStatus,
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
    is_prediction_vbook_symbol,
    market_ticker,
    off_grid_neighbors,
    parse_vbook_symbol,
)

logger = structlog.get_logger()

_EVENT_TICKER_TTL = timedelta(hours=1)
# The cutoff advances about once a day, and the live endpoints keep about a week of
# records from before it, so a cached or stale one still splits the tiers cleanly.
_CUTOFF_TTL = timedelta(minutes=10)
# Inside that week of overlap, so a cutoff kept through failed refreshes can't open a gap.
_MAX_CUTOFF_AGE = timedelta(days=3)
# The cutoff trails now by about two months: a read starting this recently never reaches it.
_LIVE_ONLY_WINDOW = timedelta(days=7)
# Bound the comma-joined `tickers=` URL parameter on /markets. Each Kalshi
# ticker is ~25 chars, so 100 keeps the query string well under typical
# server limits even with cushioning.
RESOLVE_BATCH_SIZE = 100
# Marks a cursor that continues in Kalshi's archive; live cursors pass through as-is.
_ARCHIVE_CURSOR = "historical:"
# Scans share the order-placing key's read limit, so page requests from all of them queue here.
_MAX_CONCURRENT_PAGE_REQUESTS = 2
# How long reading its market's price grid may hold up a close.
_CLOSE_GRID_SECONDS = 5.0

_KALSHI_ERROR_TYPES: tuple[type[BaseException], ...] = (KalshiAPIError, *TRANSIENT_NETWORK_ERRORS)
# A read that failed outright or came back malformed (ValueError: bad JSON, failed validation).
_READ_ERRORS: tuple[type[BaseException], ...] = (*_KALSHI_ERROR_TYPES, ValueError)

# One page of a tier: (cursor, limit) -> (items, next cursor).
type _PageFetch[T] = Callable[[str | None, int], Awaitable[tuple[list[T], str | None]]]


async def _live_then_archive[T](
    live: _PageFetch[T],
    archive: _PageFetch[T] | None,
    *,
    limit: int,
    cursor: str | None,
    max_pages: int = 1,
) -> tuple[list[T], str | None]:
    """Page through the live tier, then on into the archive (skipped when ``archive`` is None).

    The two tiers must not overlap. The page that runs out of live records is
    topped up to ``limit`` from the archive, and a cursor into the archive
    carries ``_ARCHIVE_CURSOR`` so the next call resumes there.
    """
    items: list[T] = []
    for _ in range(max_pages):
        page, cursor = await _live_then_archive_page(live, archive, limit=limit, cursor=cursor)
        items.extend(page)
        if not cursor:
            break
    return items, cursor


async def _live_then_archive_page[T](
    live: _PageFetch[T],
    archive: _PageFetch[T] | None,
    *,
    limit: int,
    cursor: str | None,
) -> tuple[list[T], str | None]:
    if archive is not None and cursor is not None and cursor.startswith(_ARCHIVE_CURSOR):
        page, next_cursor = await archive(cursor.removeprefix(_ARCHIVE_CURSOR) or None, limit)
        return page, _into_archive(next_cursor)
    page, next_cursor = await live(cursor, limit)
    if next_cursor or archive is None:
        return page, next_cursor
    room = limit - len(page)
    # A full page still reads one archive row, so its cursor only promises more when there is.
    archived, next_cursor = await archive(None, max(room, 1))
    if room == 0:
        return page, _ARCHIVE_CURSOR if archived or next_cursor else None
    return page + archived, _into_archive(next_cursor)


def _into_archive(cursor: str | None) -> str | None:
    return f"{_ARCHIVE_CURSOR}{cursor}" if cursor else None


_PREDICTION_AGENT_NOTES = """\
- Broker: Kalshi
- Prices are probabilities in dollars, between $0 and $1. YES at $0.65 = ~65% implied
- Contracts settle at $1 (YES wins) or $0 (NO wins)
- **Tickers**: use exact market tickers as returned by the market-data tools \
rather than constructing them. Series, event, and market tickers can differ — \
older series drop the KX prefix below the series level (e.g. series KXFEDHIKE \
→ event FEDHIKE → market FEDHIKE-26DEC31)
- Fees: crossing the spread pays taker, ~0.07 x P x (1-P) per contract \
(~1.75c at $0.50, scaling toward zero near $0/$1), charged on both buys and \
sells (not on settlement) — a round trip at mid-price costs ~3.5c per \
contract. A limit that rests and fills as maker is free unless get_series \
fee_type is quadratic_with_maker_fees (0.25x the taker fee on maker fills)
- Markets trade nearly 24/7 — close times are in market details
- Order IDs are time-ordered: orders placed within about a minute can share \
their first 8+ characters, so record the full ID in notes and watch conditions
- Timing: a market's trading close (close_time) can be later than when its \
outcome is decided (expected_expiration_time) — e.g. a weekly market closes \
hours after its measurement window ends. Read these timestamps and the \
settlement rules for the exact resolution window; don't infer the date from a \
calendar. Held positions show a resolution countdown
- Payout posts only once the market is finalized (settlement runs after a dispute window); a \
determined/closed result is decided but not yet credited, so that capital stays committed until \
finalized — expect a lag
- YES + NO = $1. A NO bid at $X = a YES ask at $(1-X)
- Before trading, read the settlement rules and confirm which side \
pays when your thesis is correct. "NO on >76°F" pays when temp stays \
at or below 76°F
- Threshold markets: forecast uncertainty shrinks your edge — the closer \
the forecast to the threshold, the less confident you should be
- **Order cost**: Buying YES at yes_price=X costs X per contract. Buying \
NO costs (1 - yes_price) per contract and profits yes_price if NO wins. \
Example: buy NO at yes_price=0.25 → pay $0.75/contract, profit $0.25. An \
order's limit_price stays in yes_price terms; its fill prices, entry, and P&L \
are per contract of your own side
- **Sizing**: deployable = buying_power in get_portfolio minus what your open \
buy orders still cost to fill. Max contracts = floor(deployable / cost_per_contract)
- **Orderbook**: Buying NO fills against resting YES bids, swept highest \
to lowest down to your yes_price limit. Higher YES bids = cheaper NO \
for you. Bids can vanish — re-fetch the orderbook immediately before \
placing orders on thin books. Price orders off the orderbook; summary \
quotes in market details can lag the live book"""


def off_grid_remedy(yes_price: Decimal, grid: list[PriceBand]) -> str:
    """What to tell an agent whose *yes_price* is off its market's *grid*; '' when it's on it."""
    off_grid = off_grid_neighbors(yes_price, grid)
    if off_grid is None:
        return ""
    step, nearest = off_grid
    return (
        f"yes_price {contract_price_str(yes_price)} is off this market's price "
        f"grid (${contract_price_str(step)} steps there); nearest valid: "
        + " or ".join(contract_price_str(p) for p in nearest)
    )


def _lowest_sale_price(side: ContractSide, grid: list[PriceBand]) -> Decimal:
    """The yes_price that sells *side* for the least its market's *grid* allows; a cent for
    an empty one."""
    if side is ContractSide.YES:
        return min((band.start + band.step for band in grid), default=Decimal("0.01"))
    return max((band.end - band.step for band in grid), default=Decimal("0.99"))


def contract_order_info(o: ContractOrder, symbol: str, side: OrderSide) -> BrokerOrderInfo:
    """Order *o* as the book records it, under the composite *symbol* and the *side*
    it took on that contract, which a read of the order can't tell."""
    return BrokerOrderInfo(
        order_id=o.order_id,
        client_order_id=o.client_order_id,
        symbol=symbol,
        side=side,
        qty=o.count,
        filled_qty=o.filled_count,
        filled_avg_price=o.fill_price_for(parse_vbook_symbol(symbol)[1]),
        status=o.status.value,
        total_fees=o.total_fees if o.filled_count > 0 else None,
        order_type=o.type.value,
        # YES-equivalent, as a placed order stores it.
        limit_price=o.yes_price or None,
        expires_at=o.expiration_time,
        created_time=o.created_time,
    )


class KalshiBroker:
    """PredictionBroker adapter over KalshiClient."""

    name: BrokerName = BrokerName.KALSHI
    markets: frozenset[MarketType] = frozenset({MarketType.PREDICTION})
    # Whether Printer keeps the account itself, so none exists at the exchange.
    simulated: bool = False

    def __init__(self, settings: Settings) -> None:
        self._client = KalshiClient(settings)
        self._event_ticker_cache: dict[str, tuple[str, datetime]] = {}
        self._event_ticker_locks: defaultdict[str, asyncio.Lock] = defaultdict(asyncio.Lock)
        self._event_cache: dict[str, tuple[Event, datetime]] = {}
        self._event_locks: defaultdict[str, asyncio.Lock] = defaultdict(asyncio.Lock)
        self._category_series: dict[str, tuple[frozenset[str], datetime]] = {}
        self._scan_slots = asyncio.Semaphore(_MAX_CONCURRENT_PAGE_REQUESTS)
        self._cutoff: tuple[HistoricalCutoff, datetime] | None = None  # (cutoff, fetched at)
        self._cutoff_due = datetime.min.replace(tzinfo=UTC)
        self._cutoff_error: BaseException | None = None  # the last refresh's failure, if it failed
        self._cutoff_lock = asyncio.Lock()

    @property
    def error_types(self) -> tuple[type[BaseException], ...]:
        return _KALSHI_ERROR_TYPES

    def format_error(self, e: BaseException) -> str:
        if isinstance(e, KalshiAPIError):
            remedy = f" — {e.remedy}" if e.remedy else ""
            return f"HTTP {e.status_code}: {e.body}{remedy}"
        return f"{error_text(e)} (no response received)"

    def error_status_code(self, e: BaseException) -> int | None:
        return e.status_code if isinstance(e, KalshiAPIError) else None

    def refuses_credentials(self, e: BaseException) -> bool:
        return (
            isinstance(e, KalshiAPIError)
            and e.status_code in (401, 403)
            and not e.is_transient_rejection()
        )

    @staticmethod
    def classify_market(symbol: str) -> MarketType | None:
        return MarketType.PREDICTION if is_prediction_vbook_symbol(symbol) else None

    @staticmethod
    def agent_notes(market: MarketType) -> str | None:
        if market == MarketType.PREDICTION:
            return _PREDICTION_AGENT_NOTES
        return None

    @staticmethod
    def default_index_symbol(market: MarketType) -> str | None:
        del market
        return None

    def estimate_fee_in_base(
        self,
        *,
        symbol: str,
        filled_qty: Decimal,
        filled_avg_price: Decimal,
        side: OrderSide,
    ) -> Decimal:
        del symbol, filled_qty, filled_avg_price, side
        return ZERO

    async def get_executions(self, order_id: str) -> list[Execution]:
        del order_id  # no fee is taken in contracts
        return []

    async def close(self) -> None:
        await self._client.close()

    async def get_account_summary(self) -> tuple[Decimal, Decimal, Decimal]:
        # Kalshi has no margin — settled balance is both buying power and cash.
        bal = await self._client.get_balance()
        return bal.total_value, bal.balance, bal.balance

    async def close_position(
        self,
        symbol: str,
        qty: Decimal,
        *,
        is_long: bool,
        client_order_id: str,
    ) -> BrokerOrderInfo:
        """Sell ``qty`` of the composite ``symbol`` immediate-or-cancel at its lowest price: one
        step of its market's grid, or a cent if the grid can't be read.

        The sell is reduce-only at the exchange, so it never sells more of the
        contract than the account holds; what it can't fill at once is canceled.
        """
        del is_long  # prediction contracts close via opposite-side IOC regardless.
        qty = abs(qty)
        if qty == ZERO:
            raise ValueError(f"qty must be positive, got {qty}")
        if not is_prediction_vbook_symbol(symbol):
            raise ValueError(f"Malformed Kalshi symbol (expected TICKER:side): {symbol}")
        ticker, contract_side = parse_vbook_symbol(symbol)
        grid = await self._price_grid(ticker, within=_CLOSE_GRID_SECONDS)
        order = await self.submit_order(
            ContractOrderRequest(
                ticker=ticker,
                action=ContractAction.SELL,
                side=contract_side,
                count=qty,
                yes_price=_lowest_sale_price(contract_side, grid),
                tif=ContractTimeInForce.IOC,
                client_order_id=client_order_id,
            )
        )
        if order.status == ContractOrderStatus.CANCELED and order.filled_count > 0:
            logger.warning(
                "kalshi_close_partial", symbol=symbol, requested=str(qty), filled=order.filled_count
            )
        info = contract_order_info(order, symbol, OrderSide.SELL)
        return info._replace(time_in_force=ContractTimeInForce.IOC.value)

    # ── Orders ────────────────────────────────────────────────────────────

    async def submit_order(self, request: ContractOrderRequest) -> ContractOrder:
        try:
            return await self._client.submit_order(request)
        except KalshiAPIError as e:
            if e.error_code() != "invalid_price":
                raise
            # Kalshi's body is just "invalid price": name the market's grid.
            remedy = off_grid_remedy(request.yes_price, await self._price_grid(request.ticker))
            if not remedy:
                raise
            raise KalshiAPIError(e.status_code, e.body, remedy=remedy) from e

    async def _price_grid(self, ticker: str, *, within: float | None = None) -> list[PriceBand]:
        """The market's price grid, read in *within* seconds if given; empty when it can't be."""
        try:
            async with asyncio.timeout(within):
                return await self._client.get_price_grid(ticker)
        except _READ_ERRORS as e:
            logger.warning("kalshi_price_grid_unavailable", ticker=ticker, error=error_text(e))
            return []

    async def get_order(self, order_id: str) -> ContractOrder:
        return await self._client.get_order(order_id)

    async def get_orders(
        self,
        *,
        ticker: str | None = None,
        status: str | None = None,
        min_ts: int | None = None,
        max_ts: int | None = None,
    ) -> list[ContractOrder]:
        return await self._client.get_orders(
            ticker=ticker,
            status=status,
            min_ts=min_ts,
            max_ts=max_ts,
        )

    async def cancel_order(self, order_id: str, *, symbol: str) -> Decimal | None:
        return await self._client.cancel_order(order_id, ticker=market_ticker(symbol))

    # ── Portfolio ─────────────────────────────────────────────────────────

    async def get_balance(self) -> Balance:
        return await self._client.get_balance()

    async def get_positions(self) -> list[ContractPosition]:
        return await self._client.get_positions()

    async def get_fills(
        self,
        *,
        ticker: str | None = None,
        limit: int = 100,
        cursor: str | None = None,
    ) -> tuple[list[Fill], str | None]:
        return await self._client.get_fills(ticker=ticker, limit=limit, cursor=cursor)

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
        return await self._client.get_settlements(
            ticker=ticker,
            event_ticker=event_ticker,
            min_ts=min_ts,
            max_ts=max_ts,
            limit=limit,
            cursor=cursor,
            max_pages=max_pages,
        )

    async def enrich_positions(self, positions: list[Position]) -> list[Position]:
        return await enrich_contract_positions(self.get_markets_by_tickers, positions)

    # ── Discovery / market data ──────────────────────────────────────────

    async def get_events(
        self,
        *,
        series_ticker: str | None = None,
        limit: int = 20,
        cursor: str | None = None,
        max_pages: int = 1,
    ) -> tuple[list[Event], str | None]:
        return await self._client.get_events(
            series_ticker=series_ticker, limit=limit, cursor=cursor, max_pages=max_pages
        )

    async def get_event(self, event_ticker: str) -> Event:
        return await self._cached_event(event_ticker)

    async def get_markets(
        self,
        *,
        event_ticker: str | None = None,
        series_ticker: str | None = None,
        tickers: str | None = None,
        status: str | None = None,
        limit: int = 50,
        cursor: str | None = None,
        max_pages: int = 1,
    ) -> tuple[list[Market], str | None]:
        """Markets matching the filters, continuing into Kalshi's archive when they admit
        settled markets.
        """
        if status not in (None, "settled"):
            return await self._client.get_markets(
                event_ticker=event_ticker,
                series_ticker=series_ticker,
                tickers=tickers,
                status=status,
                limit=limit,
                cursor=cursor,
                max_pages=max_pages,
            )
        if tickers:
            return await self._markets_by_ticker(
                symbols_list(tickers),
                event_ticker=event_ticker,
                series_ticker=series_ticker,
                status=status,
                limit=limit,
            )
        cutoff = (await self._historical_cutoff()).market_settled_ts

        async def live(page_cursor: str | None, page_limit: int) -> tuple[list[Market], str | None]:
            markets, next_cursor = await self._client.get_markets(
                event_ticker=event_ticker,
                series_ticker=series_ticker,
                status=status,
                min_settled_ts=int(cutoff.timestamp()) if status == "settled" else None,
                limit=page_limit,
                cursor=page_cursor,
            )
            markets = [m for m in markets if m.settlement_ts is None or m.settlement_ts >= cutoff]
            return markets, next_cursor

        async def archive(
            page_cursor: str | None, page_limit: int
        ) -> tuple[list[Market], str | None]:
            markets, next_cursor = await self._client.get_historical_markets(
                event_ticker=event_ticker,
                series_ticker=series_ticker,
                limit=page_limit,
                cursor=page_cursor,
            )
            markets = [m for m in markets if m.settlement_ts is None or m.settlement_ts < cutoff]
            return markets, next_cursor

        return await _live_then_archive(
            live, archive, limit=limit, cursor=cursor, max_pages=max_pages
        )

    async def scan_open_markets(
        self,
        *,
        series_ticker: str | None,
        min_close_ts: int | None,
        max_close_ts: int | None,
        exclude_parlays: bool,
        max_pages: int,
    ) -> AsyncGenerator[tuple[list[Market], bool]]:
        """Open markets page by page, in Kalshi's order.

        Yields (markets, more): ``more`` is True when Kalshi has pages beyond this one.
        Stops after ``max_pages``.
        """
        cursor: str | None = None
        for _ in range(max_pages):
            async with self._scan_slots:
                markets, cursor = await self._client.get_markets(
                    series_ticker=series_ticker,
                    status="open",
                    min_close_ts=min_close_ts,
                    max_close_ts=max_close_ts,
                    mve_filter="exclude" if exclude_parlays else None,
                    limit=MAX_PAGE_LIMIT,
                    cursor=cursor,
                )
            yield markets, cursor is not None
            if cursor is None:
                return

    async def _markets_by_ticker(
        self,
        tickers: list[str],
        *,
        event_ticker: str | None,
        series_ticker: str | None,
        status: str | None,
        limit: int,
    ) -> tuple[list[Market], str | None]:
        """Every requested market in one page: live first, the rest from the archive."""
        markets, _ = await self._client.get_markets(
            event_ticker=event_ticker,
            series_ticker=series_ticker,
            tickers=",".join(tickers),
            status=status,
            limit=max(limit, len(tickers)),
        )
        found = {m.ticker for m in markets}
        if missing := [t for t in tickers if t not in found]:
            archived, _ = await self._client.get_historical_markets(
                tickers=",".join(missing), limit=len(missing)
            )
            markets += archived
        return markets, None

    async def get_market(self, ticker: str) -> MarketDetail:
        """The market, read from Kalshi's archive once it has settled past the cutoff.

        A ticker neither tier knows raises the live endpoint's 404.
        """
        try:
            return await self._client.get_market(ticker)
        except KalshiAPIError as e:
            if e.status_code != 404:
                raise
            not_found = e
        try:
            return await self._client.get_market(ticker, historical=True)
        except KalshiAPIError as e:
            if e.status_code == 404:
                raise not_found from None
            raise

    async def _historical_cutoff(self) -> HistoricalCutoff:
        """Kalshi's cutoff, refreshed at most once per ``_CUTOFF_TTL``.

        After a failed refresh the cached cutoff serves while younger than
        ``_MAX_CUTOFF_AGE``; without one, callers get that failure until the next
        window. Callers arriving mid-refresh take a usable cached cutoff rather than wait.
        """
        cached = self._usable_cutoff()
        if cached is not None and (
            datetime.now(UTC) < self._cutoff_due or self._cutoff_lock.locked()
        ):
            return cached
        async with self._cutoff_lock:
            cached = self._usable_cutoff()
            if datetime.now(UTC) < self._cutoff_due:
                if cached is not None:
                    return cached
                if self._cutoff_error is not None:
                    raise self._cutoff_error.with_traceback(None)
            self._cutoff_due = datetime.now(UTC) + _CUTOFF_TTL
            try:
                # With a usable cutoff to fall back on, one attempt; the next is a window away.
                fresh = await self._client.get_historical_cutoff(retry=cached is None)
            except _READ_ERRORS as e:
                self._cutoff_error = e
                if cached is None:
                    raise
                logger.warning("kalshi_cutoff_refresh_failed", error=repr(e))
                return cached
            self._cutoff = (fresh, datetime.now(UTC))
            self._cutoff_error = None
            return fresh

    def _usable_cutoff(self) -> HistoricalCutoff | None:
        if self._cutoff is None or datetime.now(UTC) - self._cutoff[1] >= _MAX_CUTOFF_AGE:
            return None
        return self._cutoff[0]

    async def resolve_category(self, event_ticker: str) -> str:
        return (await self._cached_event(event_ticker)).category

    async def get_markets_by_tickers(self, tickers: list[str]) -> dict[str, Market]:
        """Fetch many markets in one (or few) batched requests; ticker -> Market.

        Uses the comma-joined ``tickers=`` filter on /markets so N positions cost
        a handful of requests instead of N. Fail-soft: tickers Kalshi omits (or a
        failed chunk) are simply absent from the map, and callers leave those
        positions unenriched/unsettled until the API recovers.
        """
        unique = list(dict.fromkeys(tickers))
        if not unique:
            return {}
        results = await asyncio.gather(
            *(
                self._client.get_markets(tickers=",".join(chunk), limit=len(chunk))
                for chunk in batched(unique, RESOLVE_BATCH_SIZE, strict=False)
            ),
            return_exceptions=True,
        )
        out: dict[str, Market] = {}
        for r in results:
            if isinstance(r, BaseException):
                logger.warning("kalshi_batch_market_fetch_failed", error=error_text(r))
                continue
            markets, _ = r
            for m in markets:
                out[m.ticker] = m
        return out

    async def read_markets(self, tickers: Sequence[str]) -> AsyncGenerator[list[Market]]:
        for chunk in batched(tickers, RESOLVE_BATCH_SIZE, strict=False):
            yield (await self.get_markets(tickers=",".join(chunk), limit=len(chunk)))[0]

    async def resolve_event_ticker(self, ticker: str) -> str:
        """Return event_ticker for a market ticker; cached with 1h TTL.

        Raises whatever ``get_market`` raises so callers can decide fail-closed
        semantics (the event-exposure risk path raises ToolError on failure).
        """
        cached = self._fresh_from_ticker_cache(self._event_ticker_cache, ticker)
        if cached is not None:
            return cached
        async with self._event_ticker_locks[ticker]:
            cached = self._fresh_from_ticker_cache(self._event_ticker_cache, ticker)
            if cached is not None:
                return cached
            market = await self._client.get_market(ticker)
            self._event_ticker_cache[ticker] = (market.event_ticker, datetime.now(UTC))
            return market.event_ticker

    async def resolve_event_tickers(self, tickers: list[str]) -> dict[str, str]:
        """Resolve many in one batch HTTP request. Fail-closed: raises on broker
        failure or if any requested ticker is missing from the response.
        """
        unique = list(dict.fromkeys(tickers))
        if not unique:
            return {}
        missing = [
            t for t in unique if self._fresh_from_ticker_cache(self._event_ticker_cache, t) is None
        ]
        if missing:
            results = await asyncio.gather(
                *(
                    self._client.get_markets(tickers=",".join(chunk), limit=len(chunk))
                    for chunk in batched(missing, RESOLVE_BATCH_SIZE, strict=False)
                )
            )
            now = datetime.now(UTC)
            for markets, _ in results:
                for m in markets:
                    self._event_ticker_cache[m.ticker] = (m.event_ticker, now)
        result: dict[str, str] = {}
        for t in unique:
            cached = self._fresh_from_ticker_cache(self._event_ticker_cache, t)
            if cached is None:
                raise RuntimeError(f"Kalshi did not return market metadata for {t}")
            result[t] = cached
        return result

    async def resolve_series_ticker(self, ticker: str) -> str:
        """Two-hop resolve: market ticker → event_ticker → series_ticker.

        Fail-closed: raises whatever the underlying ``get_market`` / ``get_event``
        raises, and ``RuntimeError`` if the event response has no series_ticker.
        """
        return self._series_ticker(
            await self._cached_event(await self.resolve_event_ticker(ticker))
        )

    async def series_in_category(self, category: str) -> frozenset[str]:
        """Series tickers Kalshi lists under ``category``; cached 1h when non-empty."""
        cached = self._fresh_from_ticker_cache(self._category_series, category)
        if cached is not None:
            return cached
        series = frozenset(await self._client.get_series_tickers(category))
        if series:
            self._category_series[category] = (series, datetime.now(UTC))
        return series

    async def series_of_events(self, event_tickers: Sequence[str]) -> dict[str, str]:
        """event_ticker -> series_ticker, looked up one at a time through the event cache.

        Uncached lookups queue with scan page requests. Fail-closed: raises on an
        event with no series_ticker.
        """
        series: dict[str, str] = {}
        for ticker in event_tickers:
            event = self._fresh_from_ticker_cache(self._event_cache, ticker)
            if event is None:
                async with self._scan_slots:
                    event = await self._cached_event(ticker)
            series[ticker] = self._series_ticker(event)
        return series

    @staticmethod
    def _series_ticker(event: Event) -> str:
        if not event.series_ticker:
            raise RuntimeError(f"Kalshi event {event.event_ticker} returned no series_ticker")
        return event.series_ticker

    async def _cached_event(self, event_ticker: str) -> Event:
        """The event, cached with 1h TTL; raises whatever ``get_event`` raises."""
        cached = self._fresh_from_ticker_cache(self._event_cache, event_ticker)
        if cached is not None:
            return cached
        async with self._event_locks[event_ticker]:
            cached = self._fresh_from_ticker_cache(self._event_cache, event_ticker)
            if cached is not None:
                return cached
            event = await self._client.get_event(event_ticker)
            self._event_cache[event_ticker] = (event, datetime.now(UTC))
            return event

    @staticmethod
    def _fresh_from_ticker_cache[T](cache: dict[str, tuple[T, datetime]], key: str) -> T | None:
        cached = cache.get(key)
        if cached is None:
            return None
        if datetime.now(UTC) - cached[1] >= _EVENT_TICKER_TTL:
            return None
        return cached[0]

    async def get_orderbook(self, ticker: str) -> Orderbook:
        return await self._client.get_orderbook(ticker)

    async def get_candlesticks(
        self,
        series_ticker: str,
        ticker: str,
        *,
        period_minutes: int = 1440,
        limit: int = 50,
    ) -> list[Candlestick]:
        return await self._client.get_candlesticks(
            series_ticker, ticker, period_minutes=period_minutes, limit=limit
        )

    async def get_trades(
        self,
        ticker: str,
        *,
        limit: int = 50,
        cursor: str | None = None,
        min_ts: int | None = None,
        max_pages: int = 1,
    ) -> tuple[list[Trade], str | None]:
        """Trades newest first, continuing into Kalshi's archive unless ``min_ts`` is past it."""
        if min_ts is not None and min_ts >= (datetime.now(UTC) - _LIVE_ONLY_WINDOW).timestamp():
            return await self._client.get_trades(
                ticker, limit=limit, cursor=cursor, min_ts=min_ts, max_pages=max_pages
            )
        cutoff = int((await self._historical_cutoff()).trades_created_ts.timestamp())

        async def live(page_cursor: str | None, page_limit: int) -> tuple[list[Trade], str | None]:
            return await self._client.get_trades(
                ticker,
                limit=page_limit,
                cursor=page_cursor,
                min_ts=cutoff if min_ts is None else max(min_ts, cutoff),
            )

        async def archive(
            page_cursor: str | None, page_limit: int
        ) -> tuple[list[Trade], str | None]:
            return await self._client.get_trades(
                ticker,
                limit=page_limit,
                cursor=page_cursor,
                min_ts=min_ts,
                max_ts=cutoff,
                historical=True,
            )

        return await _live_then_archive(
            live,
            archive if min_ts is None or min_ts < cutoff else None,
            limit=limit,
            cursor=cursor,
            max_pages=max_pages,
        )

    async def get_series(self, series_ticker: str) -> Series:
        return await self._client.get_series(series_ticker)

    async def search_markets(self, query: str) -> list[MarketMatch]:
        return await self._client.search_markets(query)

    async def get_tags_by_categories(self) -> dict[str, list[str]]:
        return await self._client.get_tags_by_categories()

    # ── Async context manager (parity with KalshiClient) ─────────────────

    async def __aenter__(self) -> KalshiBroker:
        await self._client.__aenter__()
        return self

    async def __aexit__(self, *_: Any) -> None:
        await self._client.__aexit__()

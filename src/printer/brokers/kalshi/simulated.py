"""SimulatedKalshiBroker — paper trading on Kalshi's live order book, filled here.

Every market read goes to the live exchange's public data, unsigned. Orders never leave
Printer: they match against that data by the rules in ``matching``, and the account they
make lives in the tracking store. The exchange's own answers are the model for every
order, receipt, refusal and book this returns.
"""

import asyncio
import json
import sys
import time
import uuid
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import ROUND_DOWN, Decimal
from itertools import batched
from typing import override

from printer.brokers.kalshi.broker import RESOLVE_BATCH_SIZE, KalshiBroker, off_grid_remedy
from printer.brokers.kalshi.client import MAX_PAGE_LIMIT, KalshiAPIError, order_from_v2_receipt
from printer.brokers.kalshi.matching import (
    Look,
    apply_prints,
    arrive,
    clamp_taken,
    cross,
    fee,
    size_ahead,
    untaken,
)
from printer.brokers.kalshi.settlement import settlement_price
from printer.config import Settings
from printer.support.types import KalshiVenue
from printer.support.utils import ONE, ZERO, gather_bounded
from printer.tracking.models import SimOrder, SimPosition
from printer.tracking.store import TrackingStore
from printer.trading.models import OrderSide, Position
from printer.trading.prediction import (
    PRICE_PRECISION,
    ContractAction,
    ContractOrder,
    ContractOrderRequest,
    ContractOrderStatus,
    ContractPosition,
    ContractSide,
    ContractTimeInForce,
    Market,
    MarketResult,
    MarketStatus,
    Orderbook,
    PriceBand,
    Series,
    Settlement,
    Trade,
    market_ticker,
    vbook_symbol,
)

# How often a market's working orders are matched against what traded there since.
_ADVANCE_SECONDS = 30
# Markets matched at once: every read draws on one per-address limit.
_ADVANCE_FANOUT = 4
# The exchange dates its answers to the second.
_CLOCK_STEP = timedelta(seconds=1)
_CENT = Decimal("0.01")


# The HTTP status Kalshi gives each refusal.
_REFUSALS = {
    "not_found": 404,
    "market_not_found": 404,
    "market_inactive": 409,
    "trading_is_paused": 409,
    "invalid_price": 400,
    "insufficient_balance": 400,
    "fill_or_kill_insufficient_resting_volume": 409,
}


def _refusal(code: str, *, remedy: str = "") -> KalshiAPIError:
    """A refusal as Kalshi words it: the message is its code in words."""
    error = {"code": code, "message": code.replace("_", " ")}
    body = json.dumps({"error": error}, separators=(",", ":"))
    return KalshiAPIError(_REFUSALS[code], body, remedy=remedy)


class SimulatedKalshiBroker(KalshiBroker):
    """A Kalshi account Printer keeps itself, trading on the live order book.

    One lock per market spans each read, match and write, so two orders never get the
    same contracts.
    """

    simulated = True

    def __init__(self, settings: Settings, store: TrackingStore) -> None:
        if settings.kalshi_venue is not KalshiVenue.SIMULATED:
            msg = f"Simulated Kalshi fills on the {settings.kalshi_venue} venue"
            raise ValueError(msg)
        super().__init__(settings)
        self._store = store
        self._starting_balance = settings.kalshi_paper_balance
        self._market_locks: defaultdict[str, asyncio.Lock] = defaultdict(asyncio.Lock)
        # Held from an order's balance check until it's saved, inside its market's lock.
        self._balance_lock = asyncio.Lock()
        self._advance_due_at: dict[str, float] = {}
        self._fee_terms: dict[str, tuple[Series, datetime]] = {}  # by series ticker

    # ── Orders ────────────────────────────────────────────────────────────

    @override
    async def submit_order(self, request: ContractOrderRequest) -> ContractOrder:
        ticker = request.ticker
        async with self._market_locks[ticker]:
            market = await self._placeable_market(request)
            series = await self._series(ticker)
            # First: an offer that came in since meets the older orders, not this one.
            look = await self._match_book(ticker, await self._store.get_working_sim_orders(ticker))
            # A URL path can reach a market by a name that isn't its ticker ("./TICKER").
            if market.ticker != ticker:
                raise _refusal("market_not_found")
            # The market can be read as it was seconds ago. A book is always current.
            if market.close_time is not None and look.at >= market.close_time:
                raise _refusal("market_inactive")
            order = SimOrder(
                order_id=str(uuid.uuid7()),
                client_order_id=request.client_order_id,
                ticker=ticker,
                action=request.action,
                side=request.side,
                yes_price=request.yes_price,
                count=request.count,
                status=ContractOrderStatus.RESTING,
                queue_ahead=ZERO,
                # Up to a second late, never early: a trade from before it can't fill it.
                tape_at=look.at + _CLOCK_STEP,
                created_at=datetime.now(UTC),
            )
            order = replace(order, queue_ahead=size_ahead(look.book, order.outcome, order.price))
            order, taken = arrive(order, request.tif, look, series)
            if request.tif is ContractTimeInForce.FOK and order.filled < order.count:
                raise _refusal("fill_or_kill_insufficient_resting_volume")
            async with self._balance_lock:
                _, buying_power, _ = await self._funds()
                cost = order.price * order.count
                cost += fee(series, order.price, order.count, maker=False)
                if order.action is ContractAction.BUY and cost > buying_power:
                    raise _refusal("insufficient_balance")
                await self._store.save_sim_orders(ticker, [order], taken)
        return order_from_v2_receipt(request, _receipt(order))

    async def _placeable_market(self, request: ContractOrderRequest) -> Market:
        """The market *request* is for, or the exchange's refusal of an order it wouldn't
        take from anyone."""
        (market, grid), exchange = await asyncio.gather(
            self._market_and_grid(request.ticker), self._client.get_exchange_status()
        )
        # Kalshi answers an order on a finalized market as on one it doesn't have.
        if market.status is MarketStatus.FINALIZED:
            raise _refusal("market_not_found")
        if remedy := off_grid_remedy(request.yes_price, grid):
            raise _refusal("invalid_price", remedy=remedy)
        if market.status is not MarketStatus.ACTIVE:
            raise _refusal("market_inactive")
        if not exchange.trading_on(market.exchange_index):
            raise _refusal("trading_is_paused")
        return market

    async def _market_and_grid(self, ticker: str) -> tuple[Market, list[PriceBand]]:
        """The market on *ticker* and its price grid, read alone: Kalshi's CDN keeps a list
        of markets for fifteen seconds and a single one for five."""
        try:
            market, grid = await self._client.get_market_and_grid(ticker)
        except KalshiAPIError as e:
            if e.status_code == 404:
                raise _refusal("market_not_found") from e
            raise
        self._note_events([market])
        return market, grid

    @override
    async def get_order(self, order_id: str) -> ContractOrder:
        order = await self._store.get_sim_order(order_id)
        if order is None:
            raise _refusal("not_found")
        return _as_read(order)

    @override
    async def get_orders(
        self,
        *,
        ticker: str | None = None,
        status: str | None = None,
        min_ts: int | None = None,
        max_ts: int | None = None,
    ) -> list[ContractOrder]:
        """The orders, after matching the working ones against what traded since.

        A failed read raises, and the next pass that is due goes on from what was saved.
        """
        await self._advance_due()
        orders = await self._store.get_sim_orders(since=datetime.fromtimestamp(min_ts or 0, UTC))
        return [
            _as_read(o)
            for o in orders
            if ticker in (None, o.ticker)
            and status in (None, o.status.value)
            and (max_ts is None or o.created_at.timestamp() <= max_ts)
        ]

    @override
    async def cancel_order(self, order_id: str, *, symbol: str) -> Decimal | None:
        """Cancel what remains after the trades that came first."""
        ticker = market_ticker(symbol)
        async with self._market_locks[ticker]:
            for market in await self._read_markets([ticker]):
                await self._advance(market)
            order = await self._store.get_sim_order(order_id)
            if order is None or order.remaining == ZERO:
                return None
            await self._store.save_sim_orders(ticker, [order.canceled()])
            return order.remaining

    # ── Matching ──────────────────────────────────────────────────────────

    async def _advance_due(self) -> None:
        """Advance each market with a working order not tried in ``_ADVANCE_SECONDS``."""
        now = time.monotonic()
        working = {o.ticker for o in await self._store.get_working_sim_orders()}
        due = [t for t in working if now >= self._advance_due_at.get(t, 0)]
        # From the attempt, not a success: a failing read isn't retried on every pass.
        self._advance_due_at |= dict.fromkeys(due, now + _ADVANCE_SECONDS)

        async def advance(market: Market) -> None:
            async with self._market_locks[market.ticker]:
                await self._advance(market)

        results = await gather_bounded(
            [advance(m) for m in await self._read_markets(due)],
            limit=_ADVANCE_FANOUT,
            return_exceptions=True,
        )
        # Again from its end: a round that outlasts the wait would find every market due
        # and, with one always refused for the rate limit, fail every pass.
        self._advance_due_at |= dict.fromkeys(due, time.monotonic() + _ADVANCE_SECONDS)
        for result in results:
            if isinstance(result, BaseException):
                raise result

    async def _advance(self, market: Market) -> None:
        """Match *market*'s working orders against what traded since, then against its
        book, or cancel them when it isn't trading any more. Its lock must be held."""
        ticker = market.ticker
        orders = await self._store.get_working_sim_orders(ticker)
        if not orders:
            return
        prints = await self._prints_since(ticker, min(o.tape_at for o in orders))
        after = apply_prints(orders, prints, await self._series(ticker))
        if market.status is not MarketStatus.ACTIVE:
            await self._store.save_sim_orders(ticker, [o.canceled() for o in after])
            return
        if after != orders:
            await self._store.save_sim_orders(ticker, after)
        await self._match_book(ticker, [o for o in after if o.remaining])

    async def _match_book(self, ticker: str, working: list[SimOrder]) -> Look:
        """Read *ticker*'s book and fill those of its *working* orders it now crosses. The
        market's lock must be held."""
        book, at = await self._client.get_orderbook_at(ticker)
        saved = await self._store.get_sim_taken(ticker)
        taken = clamp_taken(saved, book)
        after = working
        if working:
            after, taken = cross(working, book, taken, await self._series(ticker), at)
        if after != working or taken != saved:
            await self._store.save_sim_orders(ticker, after, taken)
        return Look(book, at, taken, [o for o in after if o.remaining])

    async def _prints_since(self, ticker: str, since: datetime) -> list[Trade]:
        """Every public trade on *ticker* from *since* on, over as many pages as it takes.
        Each counts once, even if one that lands meanwhile moves it onto a second page."""
        prints, _ = await self.get_trades(
            ticker, limit=MAX_PAGE_LIMIT, min_ts=int(since.timestamp()), max_pages=sys.maxsize
        )
        return list({t.trade_id: t for t in prints}.values())

    async def _read_markets(self, tickers: Sequence[str]) -> list[Market]:
        """The markets on *tickers*, settled ones included, less any Kalshi doesn't answer
        for. Raises on a failed read."""
        markets: list[Market] = []
        for chunk in batched(tickers, RESOLVE_BATCH_SIZE, strict=False):
            markets += (await self.get_markets(tickers=",".join(chunk), limit=len(chunk)))[0]
        self._note_events(markets)
        return markets

    def _note_events(self, markets: Sequence[Market]) -> None:
        """Keep the event each of *markets* names, which its fees are found by."""
        for m in markets:
            self._event_ticker_cache[m.ticker] = (m.event_ticker, datetime.now(UTC))

    async def _series(self, ticker: str) -> Series:
        """The series *ticker* belongs to, whose terms set its fees; cached 1h."""
        name = await self.resolve_series_ticker(ticker)
        series = self._fresh_from_ticker_cache(self._fee_terms, name)
        if series is None:
            series = await self.get_series(name)
            self._fee_terms[name] = (series, datetime.now(UTC))
        return series

    @override
    async def get_orderbook(self, ticker: str) -> Orderbook:
        """The book as the exchange would show it to this account: its working orders at
        their levels, and without what its orders took."""
        async with self._market_locks[ticker]:
            look = await self._match_book(ticker, await self._store.get_working_sim_orders(ticker))

        def bids(side: ContractSide) -> list[tuple[Decimal, Decimal]]:
            levels = dict(untaken(look.book, look.taken, side))
            for order in look.working:
                if order.outcome is side:
                    levels[order.price] = levels.get(order.price, ZERO) + order.remaining
            return sorted(levels.items(), reverse=True)

        return Orderbook(
            ticker=ticker, yes_bids=bids(ContractSide.YES), no_bids=bids(ContractSide.NO)
        )

    # ── Account ───────────────────────────────────────────────────────────

    async def _funds(self) -> tuple[Decimal, Decimal, list[SimPosition]]:
        """(cash, buying power, open positions): resting buys hold back what they cost."""
        # Before the cash: a fill between the two reads is then held twice, never missed.
        working = await self._store.get_working_sim_orders()
        moved, positions = await self._store.get_sim_account()
        cash = self._starting_balance + moved
        reserved = sum(
            (o.price * o.remaining for o in working if o.action is ContractAction.BUY), ZERO
        )
        return cash, cash - reserved, positions

    @override
    async def get_account_summary(self) -> tuple[Decimal, Decimal, Decimal]:
        """In whole cents, rounded down, as the exchange reads an account it keeps to
        hundredths of one."""
        cash, buying_power, positions = await self._funds()
        marked = await self.enrich_positions([_as_position(p) for p in positions])
        equity = cash + sum((p.exposure for p in marked), ZERO)
        return (
            equity.quantize(_CENT, ROUND_DOWN),
            buying_power.quantize(_CENT, ROUND_DOWN),
            cash.quantize(_CENT, ROUND_DOWN),
        )

    @override
    async def get_positions(self) -> list[ContractPosition]:
        """The open positions, once those in finalized markets are paid out."""
        _, positions = await self._store.get_sim_account()
        for market in await self._read_markets([p.ticker for p in positions]):
            if market.status is MarketStatus.FINALIZED:
                await self._settle(market)
        _, positions = await self._store.get_sim_account()
        return [
            ContractPosition.model_validate({"ticker": p.ticker, "position_fp": p.net})
            for p in positions
        ]

    async def _settle(self, market: Market) -> None:
        if market.result == MarketResult.VOID:
            await self._store.refund_sim_position(market.ticker)
            return
        payout = settlement_price(
            market.result,
            ContractSide.YES,
            avg_entry_price=ZERO,
            settlement_value=_settlement_value(market),
        )
        # None while no result is known: the session's book waits for one too.
        if payout is not None:
            await self._store.settle_sim_position(market.ticker, payout)

    @override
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
        """*ticker*'s public settlement, once finalized; the other filters don't apply."""
        del event_ticker, min_ts, max_ts, limit, cursor, max_pages
        if ticker is None:
            raise ValueError("Simulated settlements are read one market at a time")
        market = await self.get_market(ticker)
        if market.status is not MarketStatus.FINALIZED:
            return [], None
        value = _settlement_value(market)
        settlement = Settlement(
            ticker=ticker,
            event_ticker=market.event_ticker,
            market_result=market.result,
            settled_time=market.settlement_ts,
            value=int(value * 100) if value is not None else None,
        )
        return [settlement], None


def _settlement_value(market: Market) -> Decimal | None:
    """What a YES contract of a finalized *market* pays, or None where only its result
    says: a zero is a real value on a scalar market, and an omitted one on the rest."""
    if market.settlement_value == ZERO and market.result != MarketResult.SCALAR:
        return None
    return market.settlement_value


def _receipt(order: SimOrder) -> dict[str, str | None]:
    """The exchange's create receipt for *order*. Its averages are YES-equivalent dollars
    a contract, cut to the four decimals its receipts carry."""
    receipt: dict[str, str | None] = {
        "order_id": order.order_id,
        "client_order_id": order.client_order_id,
        "fill_count": f"{order.filled:.2f}",
        "remaining_count": f"{order.remaining:.2f}",
    }
    read = _as_read(order)
    average = read.fill_price_for(ContractSide.YES)
    if average is not None:
        fees = read.total_fees / read.filled_count
        receipt["average_fill_price"] = str(average.quantize(PRICE_PRECISION, ROUND_DOWN))
        receipt["average_fee_paid"] = str(fees.quantize(PRICE_PRECISION, ROUND_DOWN))
    return receipt


def _as_read(order: SimOrder) -> ContractOrder:
    """*order* as the exchange's order reads show it: on its one book of YES, where
    acquiring NO is a sell of YES."""

    def total(*, maker: bool) -> tuple[Decimal, Decimal]:
        fills = [f for f in order.fills if f.maker is maker]
        return (
            sum((f.price * f.count for f in fills), ZERO),
            sum((f.fee for f in fills), ZERO),
        )

    (taker_cost, taker_fees), (maker_cost, maker_fees) = total(maker=False), total(maker=True)
    acquires_yes = order.outcome is ContractSide.YES
    return ContractOrder(
        order_id=order.order_id,
        client_order_id=order.client_order_id,
        ticker=order.ticker,
        action=ContractAction.BUY if acquires_yes else ContractAction.SELL,
        side=ContractSide.YES,
        outcome_side=order.outcome,
        status=order.status,
        yes_price=order.yes_price,
        no_price=ONE - order.yes_price,
        count=order.count,
        remaining_count=order.remaining,
        filled_count=order.filled,
        taker_fill_cost=taker_cost,
        maker_fill_cost=maker_cost,
        taker_fees=taker_fees,
        maker_fees=maker_fees,
        created_time=order.created_at,
    )


def _as_position(position: SimPosition) -> Position:
    """A net position as a holding of one contract, for pricing."""
    side = ContractSide.YES if position.net > ZERO else ContractSide.NO
    held = abs(position.net)
    return Position(
        symbol=vbook_symbol(position.ticker, side),
        qty=held,
        side=OrderSide.BUY,
        avg_entry_price=position.average_price,
        cost_basis=held * position.average_price,
        realized_pnl=ZERO,
    )

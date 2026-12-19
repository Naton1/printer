"""Kalshi reconciliation.

``reconcile_kalshi`` is the reconcile entry point registered via
``BrokerSpec.reconcile``. A pass covers every session at once, in this order:

1. Pending orders: each working order's fills and status from the exchange.

A full pass goes on to:

2. Orphans: a session's orders the exchange has and its book doesn't.
3. Settlements: positions in finalized markets settled at their payout.
4. Drift: books against exchange positions.

When step 1 fails, steps 2-4 are skipped: the book is stale, so unbooked fills
would read as drift. With no sessions, a full pass runs step 4.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from typing import TYPE_CHECKING

import structlog

from printer.support.alerts import NOOP_ALERTS, AlertManager

if TYPE_CHECKING:
    from printer.brokers.kalshi.broker import KalshiBroker
    from printer.config import Settings
    from printer.tracking.models import OrderLog, Session

from printer.brokers.kalshi.client import KalshiAPIError
from printer.brokers.kalshi.settlement import settlement_price
from printer.core.virtual_book import (
    BrokerOrderInfo,
    VirtualBook,
    alert_persistent_drift,
    session_order_prefix,
)
from printer.support.retry import order_read_gone
from printer.support.types import MarketType
from printer.support.utils import ZERO, error_text, gather_bounded
from printer.trading.models import OrderSide, Position
from printer.trading.prediction import (
    ContractOrder,
    ContractOrderStatus,
    ContractPosition,
    ContractSide,
    MarketResult,
    MarketStatus,
    decompose_contract_positions,
    parse_vbook_symbol,
    vbook_symbol,
)

# Only FINALIZED — settlement must wait until the dispute window closes.
# Pricing uses the broader RESOLVED_MARKET_STATUSES.
_SETTLED_STATUSES = frozenset({MarketStatus.FINALIZED})

logger = structlog.get_logger()


@dataclass(slots=True)
class _BrokerQty:
    """Lightweight adapter for Kalshi positions to satisfy VirtualBook.reconcile()."""

    symbol: str
    qty: Decimal


class KalshiOrderAdapter:
    """Adapts ContractOrder to the interface expected by VirtualBook.reconcile_pending_orders.

    ``held_side`` is the contract the order's own record holds — a Kalshi read
    can't say (see ContractOrder), and fill prices are reported per contract of it.
    """

    def __init__(self, order: ContractOrder, held_side: ContractSide) -> None:
        self._order = order
        self._held_side = held_side

    @property
    def order_id(self) -> str:
        return self._order.order_id

    @property
    def status(self) -> ContractOrderStatus:
        return self._order.status

    @property
    def filled_qty(self) -> Decimal:
        return self._order.filled_count

    @property
    def filled_avg_price(self) -> Decimal | None:
        return self._order.fill_price_for(self._held_side)

    @property
    def total_fees(self) -> Decimal:
        return self._order.total_fees

    @property
    def order_type(self) -> None:
        return None

    @property
    def stop_price(self) -> None:
        return None


def resolve_orphan_intent(order: ContractOrder, held: dict[str, Decimal]) -> tuple[str, OrderSide]:
    """Book symbol and side of an order the session has no record of.

    A Kalshi read can't tell a buy YES from a sell NO (or a sell YES from a buy
    NO), so resolve it the way the exchange nets: acquiring a contract while the
    session holds the opposite one closes that holding; otherwise it opens.
    """
    if order.outcome_side is None:
        msg = f"Kalshi order {order.order_id} has no outcome_side"
        raise ValueError(msg)
    opposite = vbook_symbol(order.ticker, order.outcome_side.opposite)
    held_opposite = held.get(opposite, ZERO)
    if held_opposite > ZERO:
        if order.filled_count > held_opposite:
            logger.warning(
                "orphan_crosses_position",
                order_id=order.order_id,
                symbol=opposite,
                held=str(held_opposite),
                filled=order.filled_count,
            )
        return opposite, OrderSide.SELL
    return vbook_symbol(order.ticker, order.outcome_side), OrderSide.BUY


async def reconcile_orphaned_kalshi_orders(
    vbook: VirtualBook,
    all_orders: list[ContractOrder],
    session_id: str,
    strategy_name: str,
    *,
    broker: KalshiBroker | None = None,
) -> int:
    """Recover Kalshi orders missing from the virtual book's session order map.

    ``broker`` is accepted for symmetry with the Alpaca path; Kalshi's
    ``estimate_fee_in_base`` returns ZERO, so it has no runtime effect here.
    """
    prefix = session_order_prefix(session_id)
    orphans = [
        o
        for o in all_orders
        if o.client_order_id
        and o.client_order_id.startswith(prefix)
        and not await vbook.is_session_order(session_id, o.order_id)
    ]
    if not orphans:
        return 0
    held = {p.symbol: p.qty for p in await vbook.get_positions(session_id)}
    broker_infos: list[BrokerOrderInfo] = []
    for o in orphans:
        symbol, side = resolve_orphan_intent(o, held)
        broker_infos.append(
            BrokerOrderInfo(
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
        )
    return await vbook.reconcile_orphaned_orders(
        session_id, strategy_name, broker_infos, broker=broker
    )


async def reconcile_kalshi_position_drift(
    client: KalshiBroker,
    vbook: VirtualBook,
    *,
    alert_manager: AlertManager = NOOP_ALERTS,
) -> None:
    """Compare virtual positions against actual Kalshi positions and alert persistent drift.

    Kalshi positions are per-ticker with yes_count/no_count. Virtual book
    positions use composite keys (TICKER:yes, TICKER:no). Compares ALL
    strategies' aggregate virtual positions against broker (same as Alpaca
    drift detection). A failed positions fetch raises, failing the broker's pass.
    """
    broker_positions: list[ContractPosition] = await client.get_positions()
    # Convert Kalshi positions to common format for vbook.reconcile()
    broker_common: list[_BrokerQty] = []
    for bp in broker_positions:
        if bp.yes_count > 0:
            broker_common.append(
                _BrokerQty(vbook_symbol(bp.ticker, ContractSide.YES), bp.yes_count)
            )
        if bp.no_count > 0:
            broker_common.append(_BrokerQty(vbook_symbol(bp.ticker, ContractSide.NO), bp.no_count))
    drifts = await vbook.reconcile(broker_common, markets={MarketType.PREDICTION})
    persistent = vbook.track_persistent_drifts(drifts, scope="kalshi", now=datetime.now(UTC))
    alert_persistent_drift(alert_manager, persistent, broker_label="Kalshi")


async def reconcile_kalshi_settlements(
    client: KalshiBroker,
    vbook: VirtualBook,
    session_id: str,
    log: structlog.stdlib.BoundLogger,
) -> int:
    """Settle virtual positions whose underlying markets have resolved.

    For each open virtual position, fetches the market status. If the market
    is finalized, records the settlement payout in the virtual book
    (P&L = qty * (settlement_price - avg_entry)) and zeros the position.

    Markets in earlier states (determined, disputed, amended) are skipped
    to avoid premature settlement before the dispute window closes.

    Returns the number of positions settled.
    """
    positions: list[Position] = await vbook.get_positions(session_id)
    if not positions:
        return 0

    symbol_map, unique_tickers = decompose_contract_positions(positions)

    if not unique_tickers:
        return 0

    # Fetch market status for all tickers in one batched request
    market_map = await client.get_markets_by_tickers(unique_tickers)

    skipped_tickers = [t for t in unique_tickers if t not in market_map]
    if skipped_tickers:
        log.warning(
            "kalshi_settlement_tickers_skipped",
            count=len(skipped_tickers),
            tickers=skipped_tickers,
            hint="Markets could not be fetched — positions remain open until API recovers",
        )

    # Fetch settlement values for settled markets to get actual payouts
    settled_tickers = [
        t for t in unique_tickers if t in market_map and market_map[t].status in _SETTLED_STATUSES
    ]
    settlement_values: dict[str, int | None] = {}
    if settled_tickers:
        settlement_results = await gather_bounded(
            (client.get_settlements(ticker=t, limit=1) for t in settled_tickers),
            return_exceptions=True,
        )
        for ticker, sresult in zip(settled_tickers, settlement_results, strict=True):
            if isinstance(sresult, BaseException):
                log.warning(
                    "kalshi_settlement_value_fetch_failed",
                    ticker=ticker,
                    error=error_text(sresult),
                )
            else:
                settlements_list, _ = sresult
                if settlements_list:
                    settlement_values[ticker] = settlements_list[0].value

    # Group settleable positions by ticker
    positions_by_ticker: dict[str, list[Position]] = {}
    for p in positions:
        info = symbol_map.get(p.symbol)
        if info is None:
            continue
        ticker, _ = info
        market = market_map.get(ticker)
        if market is None or market.status not in _SETTLED_STATUSES:
            continue
        positions_by_ticker.setdefault(ticker, []).append(p)

    # Process settlements — no fee deduction here because buy/sell fees are
    # already tracked at the fill level.  Kalshi's Settlement API fee_cost is
    # a lifetime total (buy + sell fees), not a settlement-specific charge.
    settled = 0
    for ticker, ticker_positions in positions_by_ticker.items():
        market = market_map[ticker]  # guaranteed present from the filter above

        cents = settlement_values.get(ticker)
        value_dollars = Decimal(cents) / 100 if cents is not None else None
        for p in ticker_positions:
            _, held_side = symbol_map[p.symbol]
            price = settlement_price(
                market.result,
                held_side,
                avg_entry_price=p.avg_entry_price,
                settlement_value=value_dollars,
            )
            if price is None:
                # Missing settlement data (e.g. scalar without payout value)
                # — skip rather than settle incorrectly
                log.warning(
                    "kalshi_settlement_skipped_no_price",
                    ticker=ticker,
                    side=held_side.value,
                    market_result=market.result,
                )
                continue

            ok = await vbook.record_settlement(
                session_id,
                p.symbol,
                price,
                market_result=MarketResult(market.result) if market.result else None,
            )
            if ok:
                log.info(
                    "kalshi_position_settled",
                    ticker=ticker,
                    side=held_side.value,
                    qty=str(p.qty),
                    settlement_price=str(price),
                    market_result=market.result,
                )
                settled += 1

    if settled:
        log.info("kalshi_settlements_processed", count=settled, session_id=session_id)
    return settled


# ── Unified reconcile entry point ───────────────────────────────────────────


async def reconcile_kalshi(
    *,
    vbook: VirtualBook,
    broker: KalshiBroker,
    sessions: dict[str, Session],
    settings: Settings,
    log: structlog.stdlib.BoundLogger,
    full: bool,
    alert_manager: AlertManager = NOOP_ALERTS,
) -> None:
    """Reconcile Kalshi-backed sessions and drift, in the module docstring's steps.

    A failed order-batch or positions fetch raises, failing the broker's pass.
    """
    if sessions:
        # The session pass runs the drift step itself, and skips it when the
        # pending-order step fails.
        await _reconcile_kalshi_sessions(
            vbook, broker, sessions, log, full=full, alert_manager=alert_manager
        )
    elif full:
        # No sessions: drift detection still runs, so drift on an otherwise
        # idle broker is not silently missed (mirrors the Alpaca entry point).
        await reconcile_kalshi_position_drift(broker, vbook, alert_manager=alert_manager)


async def _reconcile_kalshi_sessions(
    vbook: VirtualBook,
    broker: KalshiBroker,
    sessions: dict[str, Session],
    log: structlog.stdlib.BoundLogger,
    *,
    full: bool,
    alert_manager: AlertManager = NOOP_ALERTS,
) -> None:
    """Steps 1-4 of the module docstring for ``sessions``, from one order batch."""
    # Bound the history fetch to the oldest active session's start — Kalshi's
    # /portfolio/orders supports min_ts, so we don't paginate the full
    # account history on every reconciliation pass.
    oldest_start = min(s.started_at for s in sessions.values())
    min_ts = int(oldest_start.timestamp())
    all_orders = await broker.get_orders(min_ts=min_ts)

    session_ids = set(sessions.keys())
    by_id = {o.order_id: o for o in all_orders}

    async def _get_adapted(row: OrderLog) -> KalshiOrderAdapter:
        _, held_side = parse_vbook_symbol(row.symbol)
        order = by_id.get(row.order_id)
        if order is None:
            try:
                order = await broker.get_order(row.order_id)
            except KalshiAPIError as e:
                if not order_read_gone(e, row.created_at):
                    raise
                log.warning("kalshi_order_gone_treating_as_canceled", order_id=row.order_id)
                order = ContractOrder(order_id=row.order_id, status=ContractOrderStatus.CANCELED)
        return KalshiOrderAdapter(order, held_side)

    try:
        await vbook.reconcile_pending_orders(
            _get_adapted,
            session_ids=session_ids,
            broker=broker,
        )
    except Exception as e:
        log.error(
            "kalshi_vbook_reconciliation_failed",
            error=error_text(e),
            hint="Skipping orphan recovery, settlements, and drift detection" if full else None,
            exc_info=True,
        )
        return

    if not full:
        return

    for sid, session in sessions.items():
        try:
            recovered = await reconcile_orphaned_kalshi_orders(
                vbook,
                all_orders,
                sid,
                session.strategy_name,
                broker=broker,
            )
            if recovered:
                log.warning("kalshi_orphaned_orders_recovered", session_id=sid, count=recovered)
        except Exception as e:
            log.warning("kalshi_orphan_reconciliation_failed", session_id=sid, error=error_text(e))

    for sid in sessions:
        try:
            await reconcile_kalshi_settlements(broker, vbook, sid, log)
        except Exception as e:
            log.warning(
                "kalshi_settlement_reconciliation_failed", session_id=sid, error=error_text(e)
            )

    await reconcile_kalshi_position_drift(broker, vbook, alert_manager=alert_manager)

"""Recording an order the broker accepted, and any fill it came back with, in the
virtual book."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from datetime import datetime
from decimal import Decimal
from typing import TYPE_CHECKING, Any

import structlog.stdlib

from printer.support.alerts import AlertEvent, AlertManager
from printer.support.utils import ZERO, error_text
from printer.trading.models import OrderSide

if TYPE_CHECKING:
    from printer.brokers.base import Broker
    from printer.core.virtual_book import VirtualBook


def alert_unrecorded(
    alert_manager: AlertManager,
    session_id: str | None,
    strategy_name: str | None,
    order_id: str,
    what: str,
    error: str,
) -> None:
    """Page the operator about a broker-accepted order the book couldn't save."""
    strategy = strategy_name or "unknown"
    alert_manager.send_nowait(
        AlertEvent.ORDER_UNRECORDED,
        "Order accepted but not recorded",
        f"Strategy: {strategy}\nThe broker accepted {what} {order_id}, but saving failed: "
        f"{error}\nAn order reserves nothing until a full reconcile that covers its session "
        "adopts it with its exit legs, and then only what its limit or stop price commits.",
        severity="critical",
        session_id=session_id,
        strategy=strategy,
        cooldown_scope=order_id,
    )


async def _with_single_retry(
    fn: Callable[[], Awaitable[None]],
    log: structlog.stdlib.BoundLogger,
    event_first: str,
    event_retry: str,
    **log_ctx: Any,
) -> None:
    """Try an async operation twice, logging on first failure, raising on second."""
    for attempt in range(2):
        try:
            await fn()
            return
        except Exception as e:
            if attempt == 0:
                log.error(event_first, error=error_text(e), **log_ctx)
            else:
                log.error(
                    event_retry,
                    error=error_text(e),
                    order_id=log_ctx["order_id"],
                )
                raise


async def record_vbook_order_and_fill(
    vbook: VirtualBook,
    broker: Broker,
    alert_manager: AlertManager,
    log: structlog.stdlib.BoundLogger,
    *,
    cycle_id: str | None,
    order_id: str,
    client_order_id: str,
    session_id: str,
    strategy_name: str,
    symbol: str,
    side: OrderSide,
    qty: Decimal,
    filled_qty: Decimal,
    filled_avg_price: Decimal | None,
    fee: Decimal = ZERO,
    order_type: str | None = None,
    limit_price: Decimal | None = None,
    stop_price: Decimal | None = None,
    trail_percent: Decimal | None = None,
    time_in_force: str | None = None,
    expires_at: datetime | None = None,
    extended_hours: bool | None = None,
    order_class: str = "simple",
    status: str = "submitted",
    spread_group_id: str | None = None,
    thesis: str | None = None,
    invalidation: str | None = None,
    yes_probability: float | None = None,
    risk_price: Decimal | None,
) -> None:
    """Record order and optional immediate fill in virtual book.

    ``risk_price`` is the price a risk-checked order was checked at
    (``RiskManager.check_price``), from ``spread_leg_risk_prices`` for a
    spread's leg, and None for one placed without a check. The broker order
    already succeeded — if virtual book recording fails, log and alert but
    still return so the caller doesn't re-submit; a full reconcile that covers
    the session adopts the order.
    """
    has_fill = filled_qty > 0
    try:
        await _with_single_retry(
            lambda: vbook.record_order(
                order_id=order_id,
                client_order_id=client_order_id,
                session_id=session_id,
                strategy_name=strategy_name,
                symbol=symbol,
                side=side,
                qty=qty,
                order_type=order_type,
                limit_price=limit_price,
                stop_price=stop_price,
                trail_percent=trail_percent,
                time_in_force=time_in_force,
                expires_at=expires_at,
                extended_hours=extended_hours,
                cycle_id=cycle_id,
                order_class=order_class,
                # Working until its fill is booked, so reconcile retries a failed fill write.
                status="submitted" if has_fill else status,
                spread_group_id=spread_group_id,
                thesis=thesis,
                invalidation=invalidation,
                yes_probability=yes_probability,
                risk_price=risk_price,
            ),
            log,
            "vbook_order_record_failed",
            "vbook_order_record_retry_failed",
            order_id=order_id,
            client_order_id=client_order_id,
            session_id=session_id,
            strategy=strategy_name,
            symbol=symbol,
            side=side.value,
            qty=str(qty),
        )
    except Exception as e:
        log.critical(
            "vbook_record_failed_after_broker_submit",
            order_id=order_id,
            error=error_text(e),
        )
        alert_unrecorded(alert_manager, session_id, strategy_name, order_id, "order", error_text(e))
        return

    if not has_fill:
        return
    try:
        # A pass that adopted the order first has the newer status.
        await vbook.record_fill_and_status(
            order_id,
            filled_qty,
            filled_avg_price,
            status,
            fee=fee,
            broker=broker,
            expected_status="submitted",
        )
    except Exception as e:
        # Not lost: the order stays working, so the next reconcile pass settles it.
        log.error(
            "vbook_fill_or_status_failed_after_broker_submit",
            order_id=order_id,
            error=error_text(e),
        )

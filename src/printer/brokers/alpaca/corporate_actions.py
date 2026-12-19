"""Corporate-action detection — announcement parsing and split-adjustment gating.

The reconcile drift phase calls ``plan_split_adjustments`` when a stock symbol
shows claimed drift (sessions hold it, broker qty disagrees). Auto-adjustment
is deliberately strict: it fires only for a broker-announced same-symbol split
whose ratio exactly explains the observed drift and whose basis matches — every
other shape falls through to the drift alert and the operator adjustment path.

This module holds two altitudes on purpose: Alpaca wire parsing
(``parse_corporate_actions``) and broker-agnostic gate policy
(``plan_split_adjustments``, which consumes only core/trading types). A second
equity broker would move the policy half into core; until then it lives here.
"""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import TYPE_CHECKING, Any

import structlog
from pydantic import BaseModel

from printer.core.virtual_book import AdjustmentPlan
from printer.support.utils import ZERO
from printer.tracking.models import AdjustmentKind, AdjustmentSource

if TYPE_CHECKING:
    from printer.tracking.models import PositionRow
    from printer.trading.models import BrokerPosition, ReconciliationDrift

logger = structlog.get_logger()

# Split-family action types the adjustment path understands. stock_dividends
# deliberately excluded: the API reports only a truncated float `rate`, which
# can't satisfy an exact-ratio gate.
SPLIT_ACTION_TYPES = (AdjustmentKind.FORWARD_SPLIT, AdjustmentKind.REVERSE_SPLIT)

# Relative tolerance for the basis gate. Broker avg_entry_price can differ
# slightly from the book's (fee treatment, wash-sale adjustments) — but a
# non-split coincidence (a lost session row, a doubling buy) misses by far
# more than this.
_BASIS_REL_TOL = Decimal("0.02")


class CorporateAction(BaseModel):
    """One split-family corporate action from the broker's announcements feed."""

    id: str
    kind: AdjustmentKind
    symbol: str
    new_symbol: str | None = None
    old_rate: Decimal
    new_rate: Decimal
    ex_date: date


def parse_corporate_actions(payload: dict[str, Any]) -> list[CorporateAction]:
    """Parse the v1/corporate-actions response into split-family actions."""
    grouped = payload.get("corporate_actions") or {}
    actions: list[CorporateAction] = []
    for kind in SPLIT_ACTION_TYPES:
        actions.extend(
            CorporateAction(
                id=raw["id"],
                kind=kind,
                symbol=raw["symbol"],
                new_symbol=raw.get("new_symbol"),
                old_rate=Decimal(str(raw["old_rate"])),
                new_rate=Decimal(str(raw["new_rate"])),
                ex_date=date.fromisoformat(raw["ex_date"]),
            )
            for raw in grouped.get(f"{kind}s") or []
        )
    return actions


def plan_split_adjustments(
    drift: ReconciliationDrift,
    action: CorporateAction,
    broker_position: BrokerPosition,
    session_rows: list[PositionRow],
    fills_since_ex_date: int,
) -> list[AdjustmentPlan] | None:
    """Gate one announced split against one observed drift; return per-session
    adjustment plans when every gate passes, else None (fall through to alert).

    Gates, in order (each logged on rejection):
    1. Same-symbol action (a renaming reverse split moves the position to a new
       ticker — different drift shape, operator territory).
    2. Qty, division-free: ``broker_qty * old_rate == virtual_sum * new_rate``
       exactly, and each session's ``qty * new_rate`` divisible by ``old_rate``
       (a symbol-level match can still be per-session fractional).
    3. Basis: ``broker_avg * new_rate ~= virtual_avg * old_rate`` within 2%
       relative — rejects the non-split coincidences the qty gate alone admits
       (a lost session row; an unsynced doubling buy), which a journaled wrong
       adjustment would make invisible to the ledger replay check.
    4. No fills in the symbol at/after ex_date across all sessions — a
       post-split trade makes the qty arithmetic ambiguous.
    """
    log = logger.bind(
        component="corporate_actions",
        symbol=drift.symbol,
        corporate_action_id=action.id,
        kind=action.kind,
    )
    if action.new_symbol is not None and action.new_symbol != action.symbol:
        log.info("split_gate_rejected", gate="symbol_renamed", new_symbol=action.new_symbol)
        return None

    old, new = action.old_rate, action.new_rate
    if drift.broker_qty * old != drift.virtual_sum_qty * new:
        log.info(
            "split_gate_rejected",
            gate="qty_mismatch",
            broker_qty=str(drift.broker_qty),
            virtual_sum=str(drift.virtual_sum_qty),
            old_rate=str(old),
            new_rate=str(new),
        )
        return None
    fractional = [r for r in session_rows if (r["qty"] * new) % old != ZERO]
    if fractional:
        log.info(
            "split_gate_rejected",
            gate="per_session_fractional",
            session_ids=[r["session_id"] for r in fractional],
        )
        return None

    total_qty = sum((r["qty"] for r in session_rows), ZERO)
    total_basis = sum((r["qty"] * r["avg_entry_price"] for r in session_rows), ZERO)
    if total_qty == ZERO:
        return None  # claimed-drift callers never pass this; guard the division
    virtual_avg = total_basis / total_qty
    expected = virtual_avg * old
    actual = broker_position.avg_entry_price * new
    if expected == ZERO or abs(actual - expected) / expected > _BASIS_REL_TOL:
        log.info(
            "split_gate_rejected",
            gate="basis_mismatch",
            broker_avg=str(broker_position.avg_entry_price),
            virtual_avg=str(virtual_avg),
        )
        return None

    if fills_since_ex_date > 0:
        log.info("split_gate_rejected", gate="post_ex_date_fills", fills=fills_since_ex_date)
        return None

    return [
        AdjustmentPlan(
            session_id=r["session_id"],
            symbol=drift.symbol,
            kind=action.kind,
            old_rate=old,
            new_rate=new,
            expected_qty=r["qty"],
            expected_avg=r["avg_entry_price"],
            source=AdjustmentSource.ALPACA_ANNOUNCEMENT,
            corporate_action_id=action.id,
            note=f"{action.kind} ex {action.ex_date.isoformat()}",
        )
        for r in session_rows
    ]

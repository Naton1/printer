"""Dividend and distribution income — attribute broker payments to session books.

A payment belongs to the sessions that held the shares at its record date. Under
T+1 the record date is the ex-date, so a session is entitled on the shares its
journal held from fills recorded strictly before that trade date began (20:00 ET
the evening before). The cash is split by those shares and never assigned to
shares no session held: a payment the books can't fully account for credits
what they can and alerts the operator, leaving the rest in the account unowned.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import timedelta
from decimal import Decimal

import structlog

from printer.core.ledger_check import load_session_journals, replay_session
from printer.core.virtual_book import IncomeAttribution, IncomePlan, IncomeStatus, VirtualBook
from printer.support.alerts import AlertEvent, AlertManager
from printer.support.utils import ZERO, dec_str
from printer.tracking.models import IncomeCredit
from printer.tracking.store import TrackingStore
from printer.trading.models import IncomeActivity
from printer.trading.sessions import trade_date_start

logger = structlog.get_logger()

_CREDIT_QUANT = Decimal("1E-8")
_PER_SHARE_QUANT = Decimal("1E-6")


async def attribute_income(store: TrackingStore, activity: IncomeActivity) -> IncomeAttribution:
    """Split one payment across the sessions holding its shares at the record date."""
    symbol, account_qty, record_date = activity.symbol, activity.account_qty, activity.record_date
    if symbol is None or account_qty is None or record_date is None or account_qty == ZERO:
        return IncomeAttribution(IncomeStatus.UNATTRIBUTED, [])
    cutoff = trade_date_start(record_date)
    held: dict[str, Decimal] = {}
    for session_id in await store.get_sessions_with_fills_before(symbol, cutoff):
        # Fills are stamped to the microsecond: this is the book strictly before the cutoff.
        books = replay_session(
            await load_session_journals(store, session_id), cutoff - timedelta(microseconds=1)
        )
        if (position := books.get(symbol)) is not None and position.qty != ZERO:
            held[session_id] = position.qty
    booked = sum(held.values(), ZERO)
    if booked == ZERO:
        return IncomeAttribution(IncomeStatus.UNOWNED, [])
    # The account's share count, signed as the books hold it.
    account = abs(account_qty) if booked > ZERO else -abs(account_qty)
    # Split only the cash received: over the account's shares when the books
    # hold no more than it, else over the books' own shares.
    divisor = account if abs(account) >= abs(booked) else booked
    amounts = {
        session_id: (activity.net_amount * qty / divisor).quantize(_CREDIT_QUANT)
        for session_id, qty in held.items()
    }
    # Rounded shares can miss the cash by a few 1E-8; the largest holder takes the remainder.
    largest = max(held, key=lambda session_id: abs(held[session_id]))
    amounts[largest] += (activity.net_amount * booked / divisor).quantize(_CREDIT_QUANT) - sum(
        amounts.values(), ZERO
    )
    plans = [
        IncomePlan(session_id, symbol, qty, amounts[session_id]) for session_id, qty in held.items()
    ]
    status = IncomeStatus.MATCHED if booked == account else IncomeStatus.MISMATCH
    return IncomeAttribution(status, plans)


def format_income_notice(activity: IncomeActivity, credit: IncomeCredit) -> str | None:
    """The agent's notice of one credit; None when it rounds to no cents."""
    record_date, account_qty = activity.record_date, activity.account_qty
    if record_date is None or account_qty is None:
        raise ValueError(f"Credited payment {activity.activity_id} lacks a record date or qty")
    amount = f"{abs(credit.amount):.2f}"
    if amount == "0.00":
        return None
    pay_date = activity.pay_date.isoformat()
    if (credit.amount > ZERO) == (credit.qty > ZERO):
        per_share = activity.per_share_amount
        if per_share is None:
            per_share = abs(activity.net_amount / account_qty).quantize(_PER_SHARE_QUANT)
        lead = f"{credit.symbol} paid ${dec_str(per_share)}/share on {pay_date}"
    else:
        # A withholding or fee row moves P&L against the dividend's own direction.
        lead = f"{credit.symbol} dividend adjustment on {pay_date}"
    qty = abs(credit.qty)
    shares = "share" if qty == 1 else "shares"
    held = "held" if credit.qty > ZERO else "were short"
    verb = "added to" if credit.amount > ZERO else "deducted from"
    return (
        f"{lead} for the {dec_str(qty)} {shares} you {held} at its "
        f"{record_date.isoformat()} record date: ${amount} {verb} your realized P&L."
    )


async def credit_income(vbook: VirtualBook, activity: IncomeActivity) -> IncomeAttribution:
    """Attribute one payment not yet journaled, journal it with its credits, and
    notify credited sessions of a matched payment."""
    log = logger.bind(component="income", activity_id=activity.activity_id)
    attribution = await attribute_income(vbook.store, activity)
    income_credits = await vbook.record_income(activity, attribution)
    for credit in income_credits:
        log.info(
            "income_credited",
            session_id=credit.session_id,
            symbol=credit.symbol,
            qty=str(credit.qty),
            amount=str(credit.amount),
            status=attribution.status,
        )
    if attribution.status != IncomeStatus.MATCHED:
        log.warning(
            "income_unattributed",
            symbol=activity.symbol,
            status=attribution.status,
            net_amount=str(activity.net_amount),
            credited=str(sum((c.amount for c in income_credits), ZERO)),
        )
    # A mismatch is the operator's (alerted); the agent hears only of matched credits.
    if attribution.status == IncomeStatus.MATCHED:
        for credit in income_credits:
            notice = format_income_notice(activity, credit)
            if notice is None:
                continue
            try:
                await vbook.add_system_notice(credit.session_id, notice)
            except Exception:
                log.warning("income_notice_failed", session_id=credit.session_id, exc_info=True)
    return attribution


def _exception_line(activity: IncomeActivity, attribution: IncomeAttribution) -> str:
    head = (
        f"{activity.symbol or activity.activity_type} paid {activity.pay_date.isoformat()}: "
        f"{activity.net_amount} USD"
    )
    record_date = activity.record_date.isoformat() if activity.record_date else None
    match attribution.status:
        case IncomeStatus.MISMATCH:
            booked = sum((p.qty for p in attribution.plans), ZERO)
            credited = sum((p.amount for p in attribution.plans), ZERO)
            holders = ", ".join(f"{p.session_id} ({dec_str(p.qty)})" for p in attribution.plans)
            held = (
                f"{head} on {activity.account_qty} shares at the {record_date} record date; "
                f"session books held {dec_str(booked)} ({holders})."
            )
            if abs(booked) > abs(activity.account_qty or ZERO):
                return f"{held} All of it was credited, split by book shares."
            return (
                f"{held} Credited {credited:.2f} USD by book shares; "
                f"{activity.net_amount - credited:.2f} USD stays in the account unowned."
            )
        case IncomeStatus.UNOWNED:
            return (
                f"{head} on {activity.account_qty} shares; no session held {activity.symbol} "
                f"at the {record_date} record date. It stays in the account unowned."
            )
        case IncomeStatus.UNATTRIBUTED:
            return (
                f"{head}; no share count or record date in '{activity.description}'. "
                f"It stays in the account unowned."
            )
        case _:
            raise ValueError(f"Not an income exception: {attribution.status}")


def alert_income_exceptions(
    alert_manager: AlertManager,
    exceptions: Sequence[tuple[IncomeActivity, IncomeAttribution]],
) -> None:
    """One informational alert for a pass's payments the books didn't fully account for."""
    if not exceptions:
        return
    footer = "Informational: the credits are final."
    if any(attribution.status != IncomeStatus.UNATTRIBUTED for _, attribution in exceptions):
        footer += (
            " A share-count gap most likely means Printer was down across 20:00 ET on the "
            "ex-date eve, so a fill made before it was recorded after it; otherwise check "
            "position drift for these symbols."
        )
    alert_manager.send_nowait(
        AlertEvent.INCOME_UNATTRIBUTED,
        f"Dividend income not fully credited ({len(exceptions)} payment(s))",
        "\n".join(_exception_line(*e) for e in exceptions) + "\n\n" + footer,
        severity="warning",
        # One-shot rows (the journal guarantees one send each); a cooldown would drop them.
        skip_cooldown=True,
    )

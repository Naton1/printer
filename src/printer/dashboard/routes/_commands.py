"""Operator control actions.

Each runs one action and returns its result, or raises ``HTTPException`` with
the status and the message the operator sees.
"""

from collections.abc import Awaitable, Iterator
from contextlib import contextmanager
from datetime import UTC
from decimal import Decimal

from fastapi import HTTPException

from printer.core.external_close import CloseNotRecordedError, RecordedClose, RefusalKind
from printer.core.manager import (
    LiquidationInProgressError,
    LiquidationResult,
    StartRefusedError,
    StrategyManager,
)
from printer.dashboard.formatters import fmt_pnl
from printer.dashboard.routes._ops import parse_outcome
from printer.support.text import truncate
from printer.support.utils import ZERO, dec_str, pluralize
from printer.tracking.models import AgentFeedback, OperatorOutcome, OpsFindingRow
from printer.tracking.store import TrackingStore

_NOT_MANAGED = "Session not found or not managed by this process"


async def stop_session(manager: StrategyManager, session_id: str) -> None:
    """Stop a running session once its cycle finishes."""
    if not await manager.stop_session(session_id):
        raise HTTPException(404, detail=_NOT_MANAGED)


async def force_stop_session(manager: StrategyManager, session_id: str) -> None:
    """Stop a session now, cancelling its cycle."""
    if not await manager.force_stop_session(session_id):
        raise HTTPException(404, detail=_NOT_MANAGED)


async def wake_session(manager: StrategyManager, session_id: str) -> None:
    """Wake a sleeping session into its next cycle."""
    if not await manager.wake_session(session_id):
        raise HTTPException(404, detail=_NOT_MANAGED)


async def resume_session(manager: StrategyManager, session_id: str) -> str:
    """Resume a stopped session; returns its id."""
    try:
        return await manager.resume_session(session_id)
    except ValueError as exc:
        raise HTTPException(409, detail=str(exc)) from exc


async def trigger_ops_run(manager: StrategyManager) -> None:
    """Start an ops review in the background."""
    try:
        started = await manager.trigger_ops_run()
    except StartRefusedError as exc:
        raise HTTPException(409, detail=str(exc)) from exc
    if not started:
        raise HTTPException(409, detail="An ops review is already running")


async def send_operator_message(store: TrackingStore, session_id: str, message: str) -> str:
    """Queue *message*, stripped, for the session's agent; returns its id."""
    message = message.strip()
    if not message:
        raise HTTPException(400, detail="Message cannot be empty")
    if await store.get_session(session_id) is None:
        raise HTTPException(404, detail="Session not found")
    return await store.add_operator_message(session_id, message)


def _parsed_outcome(outcome: str, note: str | None) -> tuple[OperatorOutcome | None, str | None]:
    try:
        return parse_outcome(outcome, note)
    except ValueError as exc:
        raise HTTPException(400, detail=str(exc)) from None


async def set_ops_finding_outcome(
    store: TrackingStore, finding_id: str, outcome: str, note: str | None
) -> OpsFindingRow:
    """Record the operator's outcome (``open`` reopens) on an ops finding; returns the row."""
    parsed, cleaned = _parsed_outcome(outcome, note)
    row = await store.set_ops_finding_outcome(finding_id, parsed, note=cleaned)
    if row is None:
        raise HTTPException(404, detail="Finding not found")
    return row


async def set_feedback_outcome(
    store: TrackingStore,
    feedback_id: str,
    outcome: str,
    note: str | None,
    reply: str | None,
) -> tuple[AgentFeedback, str | None]:
    """Record the operator's outcome (``open`` reopens) on agent feedback. A *reply*,
    stripped, goes first to the entry's session as an operator message naming the
    entry; when it can't be sent nothing is recorded. Returns the item and the
    message's id, None with no reply."""
    parsed, cleaned = _parsed_outcome(outcome, note)
    reply = (reply or "").strip()
    if reply and parsed is None:
        raise HTTPException(400, detail="reply requires resolved or dismissed")
    item = await store.get_feedback_by_id(feedback_id)
    if item is None:
        raise HTTPException(404, detail="Feedback not found")
    message_id = None
    if reply:
        try:
            message_id = await send_operator_message(
                store, item.session_id, _feedback_reply(item, reply)
            )
        except HTTPException as exc:
            detail = f"Nothing recorded: the reply couldn't be sent ({exc.detail})"
            raise HTTPException(exc.status_code, detail=detail) from None
    recorded = await store.set_feedback_outcome(item.id, parsed, note=cleaned)
    if recorded is None:
        raise HTTPException(404, detail="Feedback not found")
    return recorded, message_id


_REPLY_QUOTE_CHARS = 50


def _feedback_reply(item: AgentFeedback, reply: str) -> str:
    """*reply* headed by the entry it answers: its date and opening words."""
    opening = truncate(" ".join(item.message.split()), _REPLY_QUOTE_CHARS)
    return f'On your feedback of {item.created_at.astimezone(UTC):%Y-%m-%d} ("{opening}"): {reply}'


async def delete_session(manager: StrategyManager, session_id: str) -> LiquidationResult:
    """Close a stopped session's positions and cancel its other orders, then delete it
    and its data. Fails if either can't be completed: deleting would wipe the ledger
    for a position the broker still holds."""
    result = await _torn_down(manager.delete_session(session_id))
    if result.open_symbols:
        still_open = ", ".join(f"{s}{_mark(result, s)}" for s in result.open_symbols)
        raise HTTPException(409, detail=f"Nothing deleted: positions still open: {still_open}")
    if result.still_working:
        raise HTTPException(
            409,
            detail=(
                f"Orders in {', '.join(result.still_working)} are still working at the "
                "broker; try again shortly."
            ),
        )
    return result


async def liquidate_session(manager: StrategyManager, session_id: str) -> LiquidationResult:
    """Close a stopped session's positions and cancel its other orders, keeping the
    session stopped and resumable. Fails when a position is still held, or may be, with
    no close working for it, naming every position still held."""
    result = await _torn_down(manager.liquidate_session(session_id))
    if not result.unclosed:
        return result
    by_reason: dict[str | None, list[str]] = {}
    for symbol, reason in result.close_failed.items():
        by_reason.setdefault(reason, []).append(symbol)
    failures: list[str] = []
    for reason, symbols in by_reason.items():
        if reason is None:
            failures.append(
                f"The broker gave no clear answer to the close of {', '.join(symbols)}, so it "
                "may have gone through: check there before liquidating again. If it did, "
                "Printer books it by itself"
            )
            continue
        why = f"the broker refused its close ({reason})" if reason else "its close failed"
        failures.append(f"Couldn't close {', '.join(symbols)}: {why} and it's still held")
    if result.held:
        failures.append(
            f"Kept {', '.join(result.held)} so no short option is left uncovered: "
            "liquidate again, after the open if the market is closed"
        )
    if result.maybe_opened:
        failures.append(
            f"The broker couldn't be read after the orders in {', '.join(result.maybe_opened)} "
            "were cancelled, so they may have filled: liquidate again once it answers"
        )
    if failures and result.left_open:
        failures.append(f"Also still held: {_held_positions(result)}")
    detail = ". ".join(failures) + "." if failures else liquidated_label(result)
    raise HTTPException(409, detail=detail)


def _mark(result: LiquidationResult, symbol: str) -> str:
    """The mark on a position still held whose close is working at the broker or may have
    gone through there, or that was sent none, and why."""
    if result.close_failed.get(symbol, "") is None:
        return (
            " (its close may have gone through: check the broker before trying again; if it "
            "did, Printer books it by itself)"
        )
    if symbol in result.left_unread:
        return " (no close sent: the broker couldn't be read after its order was cancelled)"
    if symbol in result.left_working:
        return " (closing order already placed)"
    if symbol in result.left_unconfirmed:
        return (
            " (no close sent: Printer just found the order that opened it, and couldn't confirm "
            "that the account still holds all of it; if you closed it at the broker, record that "
            "with printer ctl record-close before trying again)"
        )
    return ""


def _held_positions(result: LiquidationResult) -> str:
    """The positions left open as ``SYMBOL QTY`` pairs, for an operator's answer."""
    return ", ".join(
        f"{symbol} {dec_str(qty)}{_mark(result, symbol)}"
        for symbol, qty in result.left_open.items()
    )


def liquidated_label(result: LiquidationResult) -> str:
    """The answer to a liquidation: how many closes it sent, and what is still held."""
    sent = f"Sent {pluralize(result.closed, 'closing order')}"
    if not result.left_open:
        return sent
    return f"{sent}; still held: {_held_positions(result)}"


_REFUSAL_STATUS = {RefusalKind.NOT_FOUND: 404, RefusalKind.CONFLICT: 409, RefusalKind.INVALID: 400}


async def record_close(
    manager: StrategyManager,
    session_id: str,
    symbol: str,
    price: Decimal,
    *,
    qty: Decimal | None,
    fee: Decimal,
    note: str | None,
) -> RecordedClose:
    """Record that a stopped session's position, or *qty* of it, was closed outside
    Printer at *price*, charged *fee*. Writes the book only; nothing goes to the broker."""
    with _refused_close():
        return await manager.record_external_close(
            session_id, symbol, price, qty=qty, fee=fee, note=note
        )


async def preview_close(
    manager: StrategyManager,
    session_id: str,
    symbol: str,
    price: Decimal,
    *,
    qty: Decimal | None,
    fee: Decimal,
) -> str:
    """The sentence the operator confirms before ``record_close`` books the same close,
    refused as that would be. Writes nothing."""
    with _refused_close():
        plan = await manager.preview_external_close(session_id, symbol, price, qty=qty, fee=fee)
    held = dec_str(abs(plan.held))
    short = " short" if plan.held < ZERO else ""
    return (
        f"{held if qty is None else format(qty, 'f')} of {held}{short} {plan.symbol} closed "
        f"outside Printer at ${price:f}, fee ${fee:f}, realizing {fmt_pnl(plan.pnl)['value']}."
    )


@contextmanager
def _refused_close() -> Iterator[None]:
    """A close the manager refuses, as the status and the reason the operator sees."""
    try:
        yield
    except CloseNotRecordedError as exc:
        raise HTTPException(_REFUSAL_STATUS[exc.kind], detail=str(exc)) from None
    except LiquidationInProgressError as exc:
        raise HTTPException(409, detail=str(exc)) from None


async def _torn_down(teardown: Awaitable[LiquidationResult | None]) -> LiquidationResult:
    """*teardown*'s result once it ran and every cancel it sent went through; raises
    when another liquidation of the session is running, the session is missing or
    running, or a cancel failed (then nothing was closed)."""
    try:
        result = await teardown
    except LiquidationInProgressError as exc:
        raise HTTPException(409, detail=str(exc)) from None
    if result is None:
        raise HTTPException(404, detail="Session not found or not stopped")
    if result.cancel_failed:
        symbols = ", ".join(result.cancel_failed)
        raise HTTPException(
            409, detail=f"Failed to cancel orders: {symbols}. No position was closed."
        )
    return result

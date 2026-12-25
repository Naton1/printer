"""Operator control actions.

Each runs one action and returns its result, or raises ``HTTPException`` with
the status and the message the operator sees.
"""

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
from printer.dashboard.routes._ops import parse_outcome
from printer.support.text import truncate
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
    """Cancel a stopped session's orders and close its positions, then delete it and
    its data. Fails if either can't be completed: deleting would wipe the ledger for a
    position the broker still holds."""
    try:
        result = await manager.delete_session(session_id)
    except LiquidationInProgressError as exc:
        raise HTTPException(409, detail=str(exc)) from None
    return _require_flat(result, still_held="Nothing deleted: positions still open: {}")


_CLOSE_FAILED = "Couldn't close {}: its close failed and it's still held"


async def liquidate_session(manager: StrategyManager, session_id: str) -> LiquidationResult:
    """Cancel a stopped session's orders and close its positions, keeping the session
    stopped and resumable. Fails naming any long option kept to cover a short."""
    try:
        result = await manager.liquidate_session(session_id)
    except LiquidationInProgressError as exc:
        raise HTTPException(409, detail=str(exc)) from None
    if result is not None and result.held:
        detail = (
            f"Kept {', '.join(result.held)} so no short option is left uncovered: "
            "liquidate again, after the open if the market is closed."
        )
        if result.close_failed:
            detail = f"{_CLOSE_FAILED.format(', '.join(result.close_failed))}. {detail}"
        raise HTTPException(409, detail=detail)
    return _require_flat(result, still_held=_CLOSE_FAILED)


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
    try:
        return await manager.record_external_close(
            session_id, symbol, price, qty=qty, fee=fee, note=note
        )
    except CloseNotRecordedError as exc:
        raise HTTPException(_REFUSAL_STATUS[exc.kind], detail=str(exc)) from None
    except LiquidationInProgressError as exc:
        raise HTTPException(409, detail=str(exc)) from None


def _require_flat(result: LiquidationResult | None, *, still_held: str) -> LiquidationResult:
    """A teardown's result once it left no order or position open; raises when
    the session is missing or running, or one is left. *still_held* words the 409 for
    positions left open, with ``{}`` for their symbols."""
    if result is None:
        raise HTTPException(404, detail="Session not found or not stopped")
    if result.cancel_failed:
        raise HTTPException(
            409, detail=f"Failed to cancel orders: {', '.join(result.cancel_failed)}"
        )
    if result.close_failed:
        raise HTTPException(409, detail=still_held.format(", ".join(result.close_failed)))
    if result.still_working:
        raise HTTPException(
            409,
            detail=(
                f"Orders in {', '.join(result.still_working)} are still working at the "
                "broker; try again shortly."
            ),
        )
    return result

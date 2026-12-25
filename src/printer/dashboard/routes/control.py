"""Agent control routes — start, stop, resume, wake, delete sessions.

Each answers with a toast. The actions shared with the ctl API run through
``_commands``; an ``HTTPException`` from a route becomes a failure toast at its
status (``_ToastRoute``).
"""

import html
from collections.abc import Callable, Coroutine
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import HTMLResponse
from fastapi.routing import APIRoute

from printer.core.manager import StrategyManager
from printer.core.strategy import StrategyNotFoundError
from printer.dashboard.deps import get_manager, get_store
from printer.dashboard.routes import _commands as commands
from printer.dashboard.routes._ops import outcome_label
from printer.support.utils import pluralize
from printer.tracking.store import TrackingStore


def _toast(
    msg: str, *, positive: bool = True, refresh: bool = True, status: int = 200
) -> HTMLResponse:
    """Build an HTMX toast response with optional page refresh trigger."""
    css = "positive" if positive else "negative"
    script = "<script>htmx.trigger(document.body,'refresh');</script>" if refresh else ""
    return HTMLResponse(
        f'<div class="toast {css}">{html.escape(msg)}</div>{script}', status_code=status
    )


class _ToastRoute(APIRoute):
    """Answers an ``HTTPException`` from the route with a failure toast at its status."""

    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        handler = super().get_route_handler()

        async def toast_failures(request: Request) -> Response:
            try:
                return await handler(request)
            except HTTPException as exc:
                return _toast(
                    str(exc.detail), positive=False, refresh=False, status=exc.status_code
                )

        return toast_failures


router = APIRouter(route_class=_ToastRoute)


@router.post("/api/strategies/start", response_class=HTMLResponse)
async def start_strategy(
    request: Request,
    manager: Annotated[StrategyManager, Depends(get_manager)],
) -> HTMLResponse:
    """Start a new session for a strategy."""
    form = await request.form()
    strategy_name = str(form.get("strategy_name", ""))
    if not strategy_name:
        raise HTTPException(400, detail="No strategy selected")
    escaped = html.escape(strategy_name)
    try:
        await manager.start_strategy(strategy_name)
    except StrategyNotFoundError:
        # Not raised: _toast would escape the quote markup.
        return HTMLResponse(
            f'<div class="toast negative">Strategy &ldquo;{escaped}&rdquo; not found</div>',
            status_code=404,
        )
    except ValueError as e:
        raise HTTPException(409, detail=str(e)) from e
    return HTMLResponse(
        f'<div class="toast positive">Started &ldquo;{escaped}&rdquo;</div>'
        "<script>"
        'document.getElementById("strategy-dialog").close();'
        'htmx.trigger(document.body,"refresh");'
        "</script>"
    )


@router.post("/api/sessions/stop-all", response_class=HTMLResponse)
async def stop_all_sessions(
    manager: Annotated[StrategyManager, Depends(get_manager)],
) -> HTMLResponse:
    """Signal all running sessions to stop (returns immediately)."""
    await manager.signal_stop_all()
    return _toast("Stopping all sessions")


@router.post("/api/sessions/force-stop-all", response_class=HTMLResponse)
async def force_stop_all_sessions(
    manager: Annotated[StrategyManager, Depends(get_manager)],
) -> HTMLResponse:
    """Force-stop all sessions immediately."""
    await manager.force_stop_all()
    return _toast("Force stopped all sessions")


@router.post("/api/sessions/{session_id}/stop", response_class=HTMLResponse)
async def stop_session(
    session_id: str,
    manager: Annotated[StrategyManager, Depends(get_manager)],
) -> HTMLResponse:
    """Stop a running session."""
    await commands.stop_session(manager, session_id)
    return _toast("Stopping — waiting for cycle to finish")


@router.post("/api/sessions/{session_id}/force-stop", response_class=HTMLResponse)
async def force_stop_session(
    session_id: str,
    manager: Annotated[StrategyManager, Depends(get_manager)],
) -> HTMLResponse:
    """Force-stop a session by cancelling its task immediately."""
    await commands.force_stop_session(manager, session_id)
    return _toast("Force stopped session")


@router.post("/api/sessions/{session_id}/resume", response_class=HTMLResponse)
async def resume_session(
    session_id: str,
    manager: Annotated[StrategyManager, Depends(get_manager)],
) -> HTMLResponse:
    """Resume a stopped session."""
    await commands.resume_session(manager, session_id)
    return _toast("Resumed session")


@router.post("/api/sessions/{session_id}/wake", response_class=HTMLResponse)
async def wake_session(
    session_id: str,
    manager: Annotated[StrategyManager, Depends(get_manager)],
) -> HTMLResponse:
    """Wake a sleeping session, triggering the next cycle immediately."""
    await commands.wake_session(manager, session_id)
    return _toast("Waking session")


@router.post("/api/ops/trigger-run", response_class=HTMLResponse)
async def trigger_ops_run(
    manager: Annotated[StrategyManager, Depends(get_manager)],
) -> HTMLResponse:
    """Manually trigger an ops monitor review."""
    await commands.trigger_ops_run(manager)
    return _toast("Ops review started")


@router.post("/api/ops/findings/{finding_id}/outcome", response_class=HTMLResponse)
async def set_ops_finding_outcome(
    request: Request,
    finding_id: str,
    store: Annotated[TrackingStore, Depends(get_store)],
) -> HTMLResponse:
    """Record the operator's outcome on an ops finding (resolved / dismissed / open)."""
    form = await request.form()
    row = await commands.set_ops_finding_outcome(
        store, finding_id, str(form.get("outcome", "")), str(form.get("note", ""))
    )
    return _toast(outcome_label(row["outcome"]))


@router.post("/api/feedback/{feedback_id}/outcome", response_class=HTMLResponse)
async def set_feedback_outcome(
    request: Request,
    feedback_id: str,
    store: Annotated[TrackingStore, Depends(get_store)],
) -> HTMLResponse:
    """Record the operator's outcome on an agent's feedback (resolved / dismissed / open),
    and send the agent a reply when one is given."""
    form = await request.form()
    item, message_id = await commands.set_feedback_outcome(
        store,
        feedback_id,
        str(form.get("outcome", "")),
        str(form.get("note", "")),
        str(form.get("reply", "")),
    )
    label = outcome_label(item.outcome)
    return _toast(f"{label}, reply sent" if message_id else label)


@router.post("/api/sessions/{session_id}/message", response_class=HTMLResponse)
async def send_operator_message(
    request: Request,
    session_id: str,
    store: Annotated[TrackingStore, Depends(get_store)],
) -> HTMLResponse:
    """Send an operator message to a session's agent."""
    form = await request.form()
    await commands.send_operator_message(store, session_id, str(form.get("message", "")))
    return _toast("Message sent")


@router.delete("/api/sessions/{session_id}", response_class=HTMLResponse)
async def delete_session_data(
    session_id: str,
    manager: Annotated[StrategyManager, Depends(get_manager)],
) -> HTMLResponse:
    """Delete a stopped session and all its data, once its orders and positions are closed."""
    await commands.delete_session(manager, session_id)
    return _toast("Session deleted")


@router.post("/api/sessions/{session_id}/liquidate", response_class=HTMLResponse)
async def liquidate_session(
    session_id: str,
    manager: Annotated[StrategyManager, Depends(get_manager)],
) -> HTMLResponse:
    """Cancel a stopped session's open orders and close its positions, keeping the session."""
    result = await commands.liquidate_session(manager, session_id)
    return _toast(f"Sent {pluralize(result.closed, 'closing order')}")

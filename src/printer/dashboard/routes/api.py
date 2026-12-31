"""JSON API routes for programmatic/CLI access to strategy control and status."""

import asyncio
from datetime import UTC, datetime
from decimal import Decimal
from typing import Annotated, Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, Request
from fastmcp import FastMCP
from fastmcp.client import Client
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from printer.config import RiskLimits, Settings, start_warning
from printer.core.external_close import book_symbol
from printer.core.manager import StrategyManager
from printer.core.readiness import model_sign_ins, system_harness
from printer.core.strategy import (
    StrategyNotFoundError,
    load_strategy,
    resolve_strategy_path,
    strategy_catalog,
)
from printer.core.virtual_book import AdjustmentPlan, format_position_adjustment_notice
from printer.dashboard.deps import (
    DashboardServices,
    dashboard_state,
    get_manager,
    get_mcp_host,
    get_services,
    get_settings,
    get_store,
    get_tool_catalog,
)
from printer.dashboard.routes import _commands as commands
from printer.dashboard.routes._data import (
    enrich_for_markets,
    list_all_tools,
    session_live_pnl,
    shown_realized,
    shown_unrealized,
)
from printer.dashboard.routes._ops import manager_account_rows, outcome_label
from printer.mcp.host import McpHost
from printer.mcp.run_context import (
    AgentRunContext,
    StrategyToolFilters,
    registered_token,
    strategy_run_fields,
)
from printer.support.model_config import (
    DEFAULT_CLAUDE_HARNESS,
    resolve_model,
    resolved_agent_effort,
    resolved_agent_model,
)
from printer.support.types import AgentRole, MarketType
from printer.support.utils import ZERO, dec_str, generate_id, share_price
from printer.tracking.models import AdjustmentKind, AdjustmentSource, Session, SessionStatus
from printer.tracking.store import TrackingStore
from printer.trading.models import Position

logger = structlog.get_logger()

# A strategy's tools are read from the running tool server; the demo runs none.
NO_TOOL_SERVER = "No tool server is running here, so a strategy's tools can't be listed."

router = APIRouter(prefix="/api/ctl")


# ── Request bodies ───────────────────────────────────────────────────────────


class _Body(BaseModel):
    """A JSON request body; a field it doesn't name is an error, not ignored."""

    model_config = ConfigDict(extra="forbid")


type _Rate = Annotated[Decimal, Field(gt=0)]


class MessageRequest(_Body):
    message: str


class AdjustPositionRequest(_Body):
    symbol: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    old_rate: _Rate
    new_rate: _Rate
    note: Annotated[str, StringConstraints(strip_whitespace=True)] = ""


class RecordCloseRequest(_Body):
    symbol: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    price: Annotated[Decimal, Field(ge=0)]
    qty: Annotated[Decimal, Field(gt=0)] | None = None
    fee: Annotated[Decimal, Field(ge=0)] = Decimal(0)
    note: Annotated[str, StringConstraints(strip_whitespace=True, max_length=500)] = ""


class OutcomeRequest(_Body):
    # Its value is checked by the command the dashboard form shares, so both answer alike.
    outcome: str
    note: str | None = None


class FeedbackOutcomeRequest(OutcomeRequest):
    reply: str | None = None


class ToolCallRequest(_Body):
    args: dict[str, Any] = Field(default_factory=dict)
    strategy: str | None = None
    read_only: bool = True
    timeout: Annotated[float, Field(gt=0)] = 120
    role: AgentRole = AgentRole.AGENT


class TestSessionRequest(_Body):
    strategy: str | None = None


# ── Read endpoints ───────────────────────────────────────────────────────────


def _serialize_session(s: Session) -> dict[str, Any]:
    """Serialize a session object to a JSON-safe dict."""
    return {
        "session_id": s.id,
        "strategy": s.strategy_name,
        "status": s.status.value,
        "cycle_count": s.cycle_count,
        "markets": sorted(m.value for m in s.market_types),
        "started_at": s.started_at.isoformat(),
        "ended_at": s.ended_at.isoformat() if s.ended_at else None,
        # A stopped session keeps its last cycle's wake time, but only a sleeping one wakes.
        "next_wake_at": (
            s.next_wake_at.isoformat()
            if s.status is SessionStatus.SLEEPING and s.next_wake_at
            else None
        ),
        "failing_since": s.failing_since.isoformat() if s.failing_since else None,
        "failing_reason": s.failing_reason,
    }


@router.get("/sessions")
async def list_sessions(
    store: Annotated[TrackingStore, Depends(get_store)],
    limit: int = 50,
    offset: int = 0,
) -> dict[str, Any]:
    """List all sessions (active first, then recent stopped)."""
    sessions = await store.list_sessions(limit=limit, offset=offset)
    return {"sessions": [_serialize_session(s) for s in sessions]}


@router.get("/sessions/{session_id}")
async def get_session(
    session_id: str,
    store: Annotated[TrackingStore, Depends(get_store)],
    clients: Annotated[DashboardServices, Depends(get_services)],
) -> dict[str, Any]:
    """Get detailed session info including positions, orders, cycles, and P&L."""
    session = await store.get_session(session_id)
    if session is None:
        raise HTTPException(404, detail="Session not found")

    # Fetch data concurrently
    positions_raw, orders, cycles, realized_rows, settlements = await asyncio.gather(
        store.virtual_book.get_positions(session_id),
        store.get_session_orders(session_id, limit=20),
        store.list_cycles(session_id=session_id, limit=10),
        store.get_realized_pnl_rows_bulk([session_id]),
        store.get_session_settlements(session_id, limit=10),
    )
    realized = realized_rows.get(session_id, [])

    # Enrich positions with live prices
    positions = await _enrich_positions(positions_raw, session.market_types, clients)

    # As the dashboard shows them: each position row to the cent, then added.
    unrealized_pnl = shown_unrealized(positions)
    total_pnl = session_live_pnl(realized, positions)

    return {
        "session": _serialize_session(session),
        "positions": [
            {
                "symbol": p.symbol,
                "qty": dec_str(p.qty),
                "side": p.side.value,
                "avg_entry_price": dec_str(p.avg_entry_price),
                "cost_basis": dec_str(p.cost_basis),
                "current_price": dec_str(p.current_price) if p.current_price is not None else None,
                "unrealized_pnl": dec_str(p.unrealized_pnl)
                if p.unrealized_pnl is not None
                else None,
            }
            for p in positions
        ],
        "recent_orders": [
            {
                "order_id": o.order_id,
                "symbol": o.symbol,
                "side": o.side,
                "qty": dec_str(o.qty),
                "order_type": o.order_type,
                "status": o.status,
                "filled_avg_price": dec_str(share_price(o.symbol, o.filled_avg_price))
                if o.filled_avg_price is not None
                else None,
                "created_at": o.created_at.isoformat(),
            }
            for o in orders
        ],
        "settlements": [
            {
                "settled_at": s.settled_at.isoformat(),
                "symbol": s.symbol,
                "qty": dec_str(s.qty),
                "price": dec_str(share_price(s.symbol, s.settlement_price)),
                "pnl": dec_str(s.pnl),
                "result": s.market_result.value if s.market_result else None,
                "source": s.source.value if s.source else None,
                "note": s.note,
            }
            for s in settlements
        ],
        "recent_cycles": [
            {
                "id": c.id,
                "status": c.status.value,
                "started_at": c.started_at.isoformat(),
                "ended_at": c.ended_at.isoformat() if c.ended_at else None,
            }
            for c in cycles
        ],
        "pnl": {
            "realized": dec_str(shown_realized(realized)),
            # The part held symbols keep from earlier trades.
            "realized_on_open": dec_str(shown_realized(p.realized_pnl for p in positions)),
            "unrealized": dec_str(unrealized_pnl) if unrealized_pnl is not None else None,
            "total": dec_str(total_pnl) if total_pnl is not None else None,
        },
    }


@router.get("/credentials")
async def credential_status(
    manager: Annotated[StrategyManager, Depends(get_manager)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> dict[str, Any]:
    """Each provider's accounts: state, cap streak, refusal and checks."""

    return {"providers": manager_account_rows(manager, settings, datetime.now(UTC))}


@router.get("/strategies")
async def list_strategies(
    settings: Annotated[Settings, Depends(get_settings)],
) -> dict[str, Any]:
    """List available strategy YAML files."""

    catalog = await asyncio.to_thread(strategy_catalog, trading_mode=settings.trading_mode)
    return {
        "strategies": [
            {
                "name": s.name,
                "description": s.description,
                "markets": [m.value for m in s.markets],
            }
            for s in catalog.strategies
        ]
    }


@router.get("/strategies/{name}")
async def get_strategy(name: str) -> dict[str, str]:
    """Return the raw YAML content of a strategy file."""

    try:
        path = resolve_strategy_path(name)
    except StrategyNotFoundError as exc:
        raise HTTPException(404, detail=f"Strategy '{name}' not found") from exc
    except ValueError as exc:
        raise HTTPException(400, detail=str(exc)) from exc
    content = await asyncio.to_thread(path.read_text, "utf-8")
    return {"name": name, "content": content}


# ── Control endpoints ────────────────────────────────────────────────────────


@router.post("/sessions/stop-all")
async def stop_all_sessions(
    manager: Annotated[StrategyManager, Depends(get_manager)],
    force: bool = False,
) -> dict[str, bool]:
    """Stop all running sessions.

    Non-force signals each session to stop and returns immediately (the cycle
    finishes in the background); poll session status for completion. Force kills
    in-flight cycles.
    """
    if force:
        await manager.force_stop_all()
    else:
        await manager.signal_stop_all()
    return {"ok": True}


@router.post("/strategies/{name}/start")
async def start_strategy(
    name: str,
    manager: Annotated[StrategyManager, Depends(get_manager)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> dict[str, Any]:
    """Start a new session for a strategy. ``warning`` says when nothing but the
    broker account bounds it."""
    try:
        session_id = await manager.start_strategy(name)
    except StrategyNotFoundError as exc:
        raise HTTPException(404, detail=f"Strategy '{name}' not found") from exc
    except ValueError as exc:
        raise HTTPException(409, detail=str(exc)) from exc
    strategy = load_strategy(name, trading_mode=settings.trading_mode)
    return {
        "session_id": session_id,
        "strategy": name,
        "warning": start_warning(settings, strategy),
    }


@router.post("/sessions/{session_id}/stop")
async def stop_session(
    session_id: str,
    manager: Annotated[StrategyManager, Depends(get_manager)],
) -> dict[str, bool]:
    """Gracefully stop a running session."""
    await commands.stop_session(manager, session_id)
    return {"ok": True}


@router.post("/sessions/{session_id}/force-stop")
async def force_stop_session(
    session_id: str,
    manager: Annotated[StrategyManager, Depends(get_manager)],
) -> dict[str, bool]:
    """Force-stop a session immediately."""
    await commands.force_stop_session(manager, session_id)
    return {"ok": True}


@router.post("/sessions/{session_id}/resume")
async def resume_session(
    session_id: str,
    manager: Annotated[StrategyManager, Depends(get_manager)],
) -> dict[str, str]:
    """Resume a stopped session."""
    return {"session_id": await commands.resume_session(manager, session_id)}


@router.post("/sessions/{session_id}/message")
async def send_operator_message(
    session_id: str,
    store: Annotated[TrackingStore, Depends(get_store)],
    body: MessageRequest,
) -> dict[str, str]:
    """Send an operator message to a session's agent."""
    msg_id = await commands.send_operator_message(store, session_id, body.message)
    return {"message_id": msg_id}


@router.post("/sessions/{session_id}/adjust-position")
async def adjust_position(
    session_id: str,
    store: Annotated[TrackingStore, Depends(get_store)],
    body: AdjustPositionRequest,
) -> dict[str, str]:
    """Operator-invoked position adjustment (splits and other whole-position
    rescales): qty scales by new_rate/old_rate, avg entry by old_rate/new_rate.
    Journaled through the same path as automatic corporate-action adjustments,
    so the ledger replay invariant holds — never edit session_positions directly.
    """
    symbol = book_symbol(body.symbol)
    session = await store.get_session(session_id)
    if session is None:
        raise HTTPException(404, detail="Session not found")
    row = await store.get_session_position(session_id, symbol)
    if row is None or row["qty"] == ZERO:
        raise HTTPException(404, detail=f"No open {symbol} position in this session")

    note = body.note or None
    plan = AdjustmentPlan(
        session_id=session_id,
        symbol=symbol,
        kind=AdjustmentKind.OPERATOR_RESCALE,
        old_rate=body.old_rate,
        new_rate=body.new_rate,
        expected_qty=row["qty"],
        expected_avg=row["avg_entry_price"],
        source=AdjustmentSource.OPERATOR,
        corporate_action_id=f"operator-{generate_id()}",
        note=note,
    )
    applied = await store.virtual_book.record_position_adjustments([plan])
    if not applied:
        raise HTTPException(409, detail="Position changed while adjusting — retry")
    adj = applied[0]
    lead = f"Your {symbol} position was adjusted to match the broker account."
    if note:
        lead += f" Context: {note}."
    await store.add_system_notice(session_id, format_position_adjustment_notice(adj, lead=lead))
    return {
        "symbol": symbol,
        "qty_before": str(adj.qty_before),
        "qty_after": str(adj.qty_after),
        "avg_entry_before": str(adj.avg_entry_before),
        "avg_entry_after": str(adj.avg_entry_after),
    }


@router.post("/sessions/{session_id}/record-close")
async def record_close(
    session_id: str,
    manager: Annotated[StrategyManager, Depends(get_manager)],
    body: RecordCloseRequest,
) -> dict[str, str]:
    """Record that a stopped session's position (or ``qty`` of it) was closed
    outside Printer, at the broker. ``price`` is the fill price as the broker shows
    it: per share for an option, the held contract's price for a prediction
    contract. ``fee`` is what the broker charged for the close, booked as Printer's
    own close books its fee. Writes the book and its settlement journal only —
    nothing is sent to the broker — so the ledger replay check holds.
    """
    close = await commands.record_close(
        manager,
        session_id,
        body.symbol,
        body.price,
        qty=body.qty,
        fee=body.fee,
        note=body.note or None,
    )
    return {
        "symbol": close.symbol,
        "qty_closed": dec_str(close.closed),
        "price": dec_str(close.price),
        "pnl": dec_str(close.pnl),
        "qty_after": dec_str(close.remaining),
    }


@router.post("/sessions/{session_id}/record-close/preview")
async def preview_close(
    session_id: str,
    manager: Annotated[StrategyManager, Depends(get_manager)],
    body: RecordCloseRequest,
) -> dict[str, str]:
    """What ``record-close`` would book for the same body, as the sentence to confirm,
    or the refusal it would give. Records nothing."""
    preview = await commands.preview_close(
        manager, session_id, body.symbol, body.price, qty=body.qty, fee=body.fee
    )
    return {"preview": preview}


@router.post("/sessions/{session_id}/wake")
async def wake_session(
    session_id: str,
    manager: Annotated[StrategyManager, Depends(get_manager)],
) -> dict[str, bool]:
    """Wake a sleeping session, triggering the next cycle immediately."""
    await commands.wake_session(manager, session_id)
    return {"ok": True}


@router.post("/ops/run")
async def trigger_ops_run(
    manager: Annotated[StrategyManager, Depends(get_manager)],
) -> dict[str, bool]:
    """Manually trigger an ops monitor review (runs in background)."""
    await commands.trigger_ops_run(manager)
    return {"ok": True}


@router.get("/ops/findings")
async def list_ops_findings(
    store: Annotated[TrackingStore, Depends(get_store)],
    limit: int = 20,
    severity: str | None = None,
    open_only: bool = False,
) -> dict[str, Any]:
    """List recent ops findings, optionally filtered by severity or to untriaged ones."""
    findings = await store.get_ops_findings(limit=limit, severity=severity, open_only=open_only)
    return {"findings": findings}


@router.post("/ops/findings/{finding_id}/outcome")
async def set_ops_finding_outcome(
    finding_id: str,
    store: Annotated[TrackingStore, Depends(get_store)],
    body: OutcomeRequest,
) -> dict[str, Any]:
    """Record the operator's outcome on a finding: ``resolved``, ``dismissed``, or ``open``."""
    row = await commands.set_ops_finding_outcome(store, finding_id, body.outcome, body.note)
    return {"finding": row, "label": outcome_label(row["outcome"])}


@router.get("/ops/findings/{finding_id}")
async def get_ops_finding(
    finding_id: str,
    store: Annotated[TrackingStore, Depends(get_store)],
) -> dict[str, Any]:
    """Get a single ops finding by ID."""
    finding = await store.get_ops_finding(finding_id)
    if finding is None:
        raise HTTPException(404, detail="Finding not found")
    return {"finding": finding}


@router.get("/feedback")
async def list_feedback(
    store: Annotated[TrackingStore, Depends(get_store)],
    limit: int = 20,
    category: str | None = None,
    strategy: str | None = None,
    open_only: bool = False,
) -> dict[str, Any]:
    """List recent agent feedback, optionally filtered or narrowed to the open queue."""
    items = await store.get_all_feedback(
        category=category, strategy_name=strategy, open_only=open_only, limit=limit
    )
    return {"feedback": [f.model_dump(mode="json") for f in items]}


@router.post("/feedback/{feedback_id}/outcome")
async def set_feedback_outcome(
    feedback_id: str,
    store: Annotated[TrackingStore, Depends(get_store)],
    body: FeedbackOutcomeRequest,
) -> dict[str, Any]:
    """Record the operator's outcome on feedback: ``resolved``, ``dismissed``, or ``open``.
    With either of the first two, a ``reply`` goes to the entry's agent as an operator
    message, read at its next cycle; ``message_id`` is its id. Nothing is recorded when
    the reply can't be sent."""
    item, message_id = await commands.set_feedback_outcome(
        store, feedback_id, body.outcome, body.note, body.reply
    )
    return {
        "feedback": item.model_dump(mode="json"),
        "label": outcome_label(item.outcome),
        "message_id": message_id,
    }


@router.get("/feedback/{feedback_id}")
async def get_feedback_item(
    feedback_id: str,
    store: Annotated[TrackingStore, Depends(get_store)],
) -> dict[str, Any]:
    """Get a single feedback item by ID."""
    item = await store.get_feedback_by_id(feedback_id)
    if item is None:
        raise HTTPException(404, detail="Feedback not found")
    return {"feedback": item.model_dump(mode="json")}


@router.delete("/sessions/{session_id}")
async def delete_session(
    session_id: str,
    manager: Annotated[StrategyManager, Depends(get_manager)],
) -> dict[str, bool]:
    """Delete a stopped session and all its data.

    Closes open positions and cancels other open orders first — deleting wipes the
    session's ledger, so a live broker position must not survive it. Returns 409,
    deleting nothing, if an order couldn't be cancelled, a position is still held
    after the closes, or a liquidation is already running.
    """
    await commands.delete_session(manager, session_id)
    return {"ok": True}


@router.post("/sessions/{session_id}/liquidate")
async def liquidate_session(
    session_id: str,
    manager: Annotated[StrategyManager, Depends(get_manager)],
) -> dict[str, Any]:
    """Close each position of a stopped session and cancel its other open orders, leaving
    a market close already working in place; the session stays stopped and resumable.
    A long option covering a short is sold only once the book shows the short bought
    back. Returns the number of positions a closing order went out for, ``left_open``:
    each position still held when it answers, with its quantity, ``left_working``:
    those of them with a close still working, and ``label``, the answer in words. 409
    if an order couldn't be cancelled, a position is still held, or may be, with no close
    working for it, or a liquidation is already running.
    """
    result = await commands.liquidate_session(manager, session_id)
    return {
        "closed": result.closed,
        "left_open": {symbol: dec_str(qty) for symbol, qty in result.left_open.items()},
        "left_working": result.left_working,
        "label": commands.liquidated_label(result),
    }


# ── Tool testing endpoints ────────────────────────────────────────────────


async def _test_run_context(
    settings: Settings,
    manager: StrategyManager,
    strategy_name: str | None,
    read_only: bool = True,
    role: AgentRole = AgentRole.AGENT,
) -> AgentRunContext:
    """An AgentRunContext for ad-hoc tool testing — no cycle or run id, so test calls
    have no audit target and stay log-only: *strategy_name*'s, or with none, one on a
    signed-in harness (``system_harness``), Claude when none is."""
    if strategy_name:
        return await asyncio.to_thread(
            _strategy_test_context, settings, strategy_name, read_only, role
        )
    signed_in = await model_sign_ins(
        settings, manager.credentials, manager.openai_auth, manager.claude_code, fresh=False
    )
    harness = system_harness(signed_in) or DEFAULT_CLAUDE_HARNESS
    default_model, default_effort = resolve_model(
        AgentRole.AGENT, harness, defaults=settings.models
    )
    return AgentRunContext(
        cycle_id=None,
        session_id="",
        strategy_name="_test",
        read_only=read_only,
        risk_overrides=RiskLimits(),
        unrestricted=False,
        capital_allocation=None,
        market_types=frozenset(MarketType),
        harness=harness,
        model=default_model,
        effort=default_effort,
        role=role,
        strategy_tools=StrategyToolFilters(),
    )


def _strategy_test_context(
    settings: Settings, strategy_name: str, read_only: bool | None, role: AgentRole
) -> AgentRunContext:
    """The tool-testing context of strategy *strategy_name*: read-only as *read_only*
    says, or with None as its agent runs (a test strategy's is)."""
    strategy = load_strategy(strategy_name, settings.trading_mode)
    return AgentRunContext(
        **strategy_run_fields(strategy),
        cycle_id=None,
        session_id="",
        read_only=strategy.test if read_only is None else read_only,
        risk_overrides=strategy.risk or RiskLimits(),
        unrestricted=False,
        harness=strategy.harness,
        model=resolved_agent_model(strategy.model, strategy.harness, settings.models),
        effort=resolved_agent_effort(strategy.effort, strategy.harness, settings.models),
        role=role,
    )


@router.get("/tools")
async def list_tools(
    request: Request,
    mcp_host: Annotated[McpHost, Depends(get_mcp_host)],
    catalog: Annotated[FastMCP | None, Depends(get_tool_catalog)],
    settings: Annotated[Settings, Depends(get_settings)],
    strategy: str | None = None,
) -> dict[str, Any]:
    """List available MCP tools. Optionally filter by strategy context."""
    if strategy:
        if mcp_host.mcp is None:
            raise HTTPException(503, detail=NO_TOOL_SERVER)
        # The tools its agent gets, read over a real MCP connection. The token only
        # lists them and is dropped, so it needn't be read-only to be safe.
        try:
            run_context = await asyncio.to_thread(
                _strategy_test_context, settings, strategy, None, AgentRole.AGENT
            )
        except StrategyNotFoundError as exc:
            raise HTTPException(404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(400, detail=str(exc)) from exc
        async with registered_token(mcp_host.registry, run_context, settings=settings) as token:
            async with Client(dashboard_state(request.app).mcp_url, auth=token) as client:
                tools = await client.list_tools()
            return {
                "tools": [t.model_dump(by_alias=True, exclude_none=True) for t in tools],
                "strategy": strategy,
            }

    # No strategy filter — show all tools
    return {"tools": await list_all_tools(catalog)}


@router.post("/tools/{tool_name}/call")
async def call_tool(
    tool_name: str,
    request: Request,
    mcp_host: Annotated[McpHost, Depends(get_mcp_host)],
    settings: Annotated[Settings, Depends(get_settings)],
    manager: Annotated[StrategyManager, Depends(get_manager)],
    body: ToolCallRequest,
) -> dict[str, Any]:
    """Call an MCP tool with given arguments through the full auth stack."""
    try:
        run_context = await _test_run_context(
            settings, manager, body.strategy, body.read_only, role=body.role
        )
    except StrategyNotFoundError as exc:
        raise HTTPException(404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, detail=str(exc)) from exc
    async with registered_token(mcp_host.registry, run_context, settings=settings) as token:
        try:
            async with Client(dashboard_state(request.app).mcp_url, auth=token) as client:
                result = await client.call_tool(tool_name, body.args, timeout=body.timeout)
            return {
                "tool": tool_name,
                "is_error": result.is_error,
                "content": [b.model_dump(by_alias=True, exclude_none=True) for b in result.content],
                "structured_content": result.structured_content,
            }
        except Exception as exc:
            raise HTTPException(422, detail=str(exc)) from exc


@router.post("/test-session")
async def create_test_session(
    request: Request,
    mcp_host: Annotated[McpHost, Depends(get_mcp_host)],
    settings: Annotated[Settings, Depends(get_settings)],
    manager: Annotated[StrategyManager, Depends(get_manager)],
    body: TestSessionRequest | None = None,
) -> dict[str, Any]:
    """Create a long-lived test session for external MCP clients (e.g. MCP Inspector)."""
    strategy = body.strategy if body else None
    try:
        run_context = await _test_run_context(settings, manager, strategy)
    except StrategyNotFoundError as exc:
        raise HTTPException(404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, detail=str(exc)) from exc

    # Clean up previous test token
    state = dashboard_state(request.app)
    if state.test_token is not None:
        mcp_host.registry.deregister(state.test_token)

    token = mcp_host.registry.register(run_context, settings)
    state.test_token = token
    return {
        "mcp_url": state.mcp_url,
        "token": token,
        "strategy": strategy or "_test",
    }


@router.delete("/test-session")
async def delete_test_session(
    request: Request,
    mcp_host: Annotated[McpHost, Depends(get_mcp_host)],
) -> dict[str, bool]:
    """Clean up the test session token."""
    state = dashboard_state(request.app)
    if state.test_token is not None:
        mcp_host.registry.deregister(state.test_token)
        state.test_token = None
    return {"ok": True}


# ── Helpers ──────────────────────────────────────────────────────────────────


async def _enrich_positions(
    positions: list[Position],
    market_types: frozenset[MarketType],
    clients: DashboardServices,
) -> list[Position]:
    """Enrich positions with live market prices, swallowing errors."""
    try:
        return await enrich_for_markets(positions, market_types, clients=clients)
    except Exception:
        logger.warning("api_position_enrich_failed", exc_info=True)
        return positions

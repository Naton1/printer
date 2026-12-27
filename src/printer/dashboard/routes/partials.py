"""HTMX partial route handlers."""

import asyncio
from datetime import UTC, datetime
from typing import Annotated, Any

import structlog
from fastapi import APIRouter, Depends, Request
from fastapi.responses import HTMLResponse
from fastmcp import FastMCP

from printer.config import Settings, effective_notes_budget
from printer.core.manager import StrategyManager
from printer.core.trade_replay import load_trade_journal, replay_trades
from printer.dashboard.deps import (
    DashboardServices,
    get_manager,
    get_services,
    get_settings,
    get_store,
    get_tool_catalog,
)
from printer.dashboard.routes._attention import build_attention
from printer.dashboard.routes._calendar import build_portfolio_calendar, build_session_calendar
from printer.dashboard.routes._data import (
    DEFAULT_PAGE_SIZE,
    PageInfo,
    PerPage,
    build_session_rows,
    build_summary,
    fetch_cycles_page,
    fetch_enriched_position_rows,
    fetch_enriched_positions,
    fetch_live_metrics_batch,
    fetch_portfolio_data,
    get_templates,
    home_figures,
    list_summary_sessions,
    load_strategy_if_present,
    next_cycle_limits,
    portfolio_context,
    prepare_risk_data,
    render_run_log,
    split_sessions,
)
from printer.dashboard.routes._dreamers import (
    build_dream_rows,
    dream_header_context,
)
from printer.dashboard.routes._formatting import (
    closed_position_to_row,
    format_fill_rows,
    format_forecasts,
    format_open_order_rows,
    format_order_rows,
    format_round_trip_rows,
    format_settlement_rows,
    format_symbol_attribution,
    format_tool_call_rows,
    format_watcher_checks,
)
from printer.dashboard.routes._fragments import (
    activity_fill_rows,
    cycle_header_context,
    cycle_structured_context,
    dream_output_context,
    ops_run_header_context,
    recent_tool_calls_context,
    run_header_context,
    session_output_context,
    subagent_usage_context,
    tool_catalog_context,
    watcher_check_header_context,
    watcher_header_context,
)
from printer.dashboard.routes._ops import (
    build_ops_finding_rows,
    build_ops_run_rows,
    feedback_context,
    findings_context,
    manager_account_rows,
)
from printer.dashboard.routes._runs import build_runs_context
from printer.dashboard.routes._session_header import load_session_header
from printer.dashboard.routes._setup import build_setup, resume_confirms
from printer.support.types import AgentHarnessType, AgentRole
from printer.tracking.models import SessionStatus
from printer.tracking.store import TrackingStore

logger = structlog.get_logger()

router = APIRouter()


# ── Runs partials ────────────────────────────────────────────────────────────


@router.get("/partials/runs/{run_id}/header", response_class=HTMLResponse)
async def run_header_partial(
    request: Request,
    run_id: str,
    store: Annotated[TrackingStore, Depends(get_store)],
) -> HTMLResponse:
    """HTMX partial: run status header + result block."""
    run = await store.get_agent_run(run_id)
    if run is None:
        return HTMLResponse("")
    return get_templates(request).TemplateResponse(
        request,
        "_runs/detail_header.html",
        await run_header_context(store, run),
    )


@router.get("/partials/runs/{run_id}/tool-calls", response_class=HTMLResponse)
async def run_tool_calls_partial(
    request: Request,
    run_id: str,
    store: Annotated[TrackingStore, Depends(get_store)],
    page: int = 1,
    per_page: PerPage = DEFAULT_PAGE_SIZE,
) -> HTMLResponse:
    """HTMX partial: paginated tool calls for a single agent run."""
    total = await store.count_tool_calls_by_run(run_id)
    page_info = PageInfo.validated(page, per_page, total)
    tool_calls = await store.get_tool_calls_by_run(
        run_id,
        limit=page_info.per_page,
        offset=page_info.offset,
    )
    tc_url_prefix = f"/partials/runs/{run_id}/tool-calls"
    return get_templates(request).TemplateResponse(
        request,
        "_shared/tool_calls_table.html",
        {
            "tool_call_rows": format_tool_call_rows(tool_calls),
            "tc_page_info": page_info,
            "tc_entity_id": run_id,
            "tc_url_prefix": tc_url_prefix,
            "tc_empty_label": "the agent calls",
        },
    )


@router.get("/partials/runs", response_class=HTMLResponse)
async def runs_partial(
    request: Request,
    store: Annotated[TrackingStore, Depends(get_store)],
    page: int = 1,
    per_page: PerPage = DEFAULT_PAGE_SIZE,
    agent_type: str = "",
    session_id: str = "",
) -> HTMLResponse:
    """HTMX partial: paginated agent-runs table."""
    context = await build_runs_context(
        store,
        page=page,
        per_page=per_page,
        agent_type=agent_type,
        session_id=session_id,
    )
    return get_templates(request).TemplateResponse(request, "_runs/table.html", context)


# ── Ops partials ─────────────────────────────────────────────────────────────


@router.get("/partials/ops/runs", response_class=HTMLResponse)
async def ops_runs_partial(
    request: Request,
    store: Annotated[TrackingStore, Depends(get_store)],
    settings: Annotated[Settings, Depends(get_settings)],
    page: int = 1,
    per_page: PerPage = DEFAULT_PAGE_SIZE,
) -> HTMLResponse:
    """HTMX partial: ops runs table with pagination."""

    total = await store.count_ops_runs()
    page_info = PageInfo.validated(page, per_page, total)
    runs = await store.get_ops_runs(limit=page_info.per_page, offset=page_info.offset)
    return get_templates(request).TemplateResponse(
        request,
        "_ops/runs.html",
        {
            "runs": build_ops_run_rows(runs),
            "runs_page_info": page_info,
            "interval_hours": settings.ops_monitor_interval_hours,
        },
    )


@router.get("/partials/ops/accounts", response_class=HTMLResponse)
async def ops_accounts_partial(
    request: Request,
    manager: Annotated[StrategyManager, Depends(get_manager)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> HTMLResponse:
    """HTMX partial: the accounts panel."""

    providers = manager_account_rows(manager, settings, datetime.now(UTC))
    return get_templates(request).TemplateResponse(
        request, "_ops/accounts.html", {"providers": providers}
    )


@router.get("/partials/ops/findings", response_class=HTMLResponse)
async def ops_findings_partial(
    request: Request,
    store: Annotated[TrackingStore, Depends(get_store)],
    page: int = 1,
    per_page: PerPage = DEFAULT_PAGE_SIZE,
    show: str = "open",
) -> HTMLResponse:
    """HTMX partial: ops findings cards with pagination (open unless ``show=all``)."""

    ctx = await findings_context(store, show=show, page=page, per_page=per_page)
    return get_templates(request).TemplateResponse(request, "_ops/findings.html", ctx)


@router.get("/partials/ops/feedback", response_class=HTMLResponse)
async def ops_feedback_partial(
    request: Request,
    store: Annotated[TrackingStore, Depends(get_store)],
    page: int = 1,
    per_page: PerPage = DEFAULT_PAGE_SIZE,
    show: str = "open",
) -> HTMLResponse:
    """HTMX partial: agent feedback across sessions with pagination (the open queue
    unless ``show=all``)."""

    ctx = await feedback_context(store, show=show, page=page, per_page=per_page)
    return get_templates(request).TemplateResponse(request, "_ops/feedback.html", ctx)


@router.get("/partials/ops/findings/{finding_id}", response_class=HTMLResponse)
async def ops_finding_partial(
    request: Request,
    finding_id: str,
    store: Annotated[TrackingStore, Depends(get_store)],
) -> HTMLResponse:
    """HTMX partial: one finding with its outcome controls."""

    row = await store.get_ops_finding(finding_id)
    if row is None:
        return HTMLResponse("")
    return get_templates(request).TemplateResponse(
        request,
        "_ops/finding_detail.html",
        {"f": build_ops_finding_rows([row])[0]},
    )


@router.get("/partials/ops/{run_id}/header", response_class=HTMLResponse)
async def ops_run_header_partial(
    request: Request,
    run_id: str,
    store: Annotated[TrackingStore, Depends(get_store)],
) -> HTMLResponse:
    """HTMX partial: ops run status header, assessment, error, findings."""

    run = await store.get_ops_run(run_id)
    if not run:
        return HTMLResponse("")
    return get_templates(request).TemplateResponse(
        request,
        "_ops/header.html",
        await ops_run_header_context(store, run),
    )


@router.get("/partials/ops/{run_id}/output", response_class=HTMLResponse)
async def ops_run_output_partial(
    request: Request,
    run_id: str,
    store: Annotated[TrackingStore, Depends(get_store)],
) -> HTMLResponse:
    """HTMX partial: ops run agent log."""
    return get_templates(request).TemplateResponse(
        request,
        "_ops/output.html",
        {"output_html": await render_run_log(store, run_id)},
    )


# ── Session partials ─────────────────────────────────────────────────────────


@router.get("/partials/summary-bar", response_class=HTMLResponse)
async def summary_bar_partial(
    request: Request,
    store: Annotated[TrackingStore, Depends(get_store)],
    clients: Annotated[DashboardServices, Depends(get_services)],
) -> HTMLResponse:
    """HTMX partial: summary bar stats."""
    sessions = await list_summary_sessions(store)
    metrics = await fetch_live_metrics_batch(store, sessions, clients)
    summary = await build_summary(store, sessions, await home_figures(store, sessions, metrics))

    return get_templates(request).TemplateResponse(
        request,
        "_shared/summary_tiles.html",
        {"summary": summary},
    )


@router.get("/partials/attention", response_class=HTMLResponse)
async def attention_partial(
    request: Request,
    store: Annotated[TrackingStore, Depends(get_store)],
    manager: Annotated[StrategyManager, Depends(get_manager)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> HTMLResponse:
    """HTMX partial: the home attention line."""
    attention = await build_attention(store, manager.credentials, datetime.now(UTC))
    return get_templates(request).TemplateResponse(
        request,
        "_shared/attention_partial.html",
        {"attention": attention, "setup": await build_setup(settings, manager, store)},
    )


@router.get("/partials/ops-badge", response_class=HTMLResponse)
async def ops_badge_partial(
    request: Request,
    store: Annotated[TrackingStore, Depends(get_store)],
    manager: Annotated[StrategyManager, Depends(get_manager)],
) -> HTMLResponse:
    """HTMX partial: the Ops nav badge — how many attention items need the operator."""
    attention = await build_attention(store, manager.credentials, datetime.now(UTC))
    return get_templates(request).TemplateResponse(
        request, "_shared/ops_badge.html", {"needs_you": len(attention.needs_you)}
    )


@router.get("/partials/sessions-active", response_class=HTMLResponse)
async def sessions_active_partial(
    request: Request,
    store: Annotated[TrackingStore, Depends(get_store)],
    clients: Annotated[DashboardServices, Depends(get_services)],
) -> HTMLResponse:
    """HTMX partial: every live session, the home table's Active group."""
    sessions = await list_summary_sessions(store)
    live = [s for s in sessions if s.status is not SessionStatus.STOPPED]
    figures = await home_figures(store, live, await fetch_live_metrics_batch(store, live, clients))
    return get_templates(request).TemplateResponse(
        request,
        "_shared/sessions_active.html",
        {
            "live_rows": await build_session_rows(store, live, figures),
            "stopped_total": len(sessions) - len(live),
        },
    )


@router.get("/partials/sessions-table", response_class=HTMLResponse)
async def sessions_table_partial(
    request: Request,
    store: Annotated[TrackingStore, Depends(get_store)],
    clients: Annotated[DashboardServices, Depends(get_services)],
    settings: Annotated[Settings, Depends(get_settings)],
    page: int = 1,
    per_page: PerPage = DEFAULT_PAGE_SIZE,
) -> HTMLResponse:
    """HTMX partial: a page of the stopped sessions, the home table's Stopped group,
    with the fold's count out of band."""
    _, stopped, page_info = split_sessions(await list_summary_sessions(store), page, per_page)
    metrics, confirms = await asyncio.gather(
        fetch_live_metrics_batch(store, stopped, clients), resume_confirms(settings, stopped)
    )
    figures = await home_figures(store, stopped, metrics)
    rows = await build_session_rows(store, stopped, figures, resume_confirms=confirms)
    return get_templates(request).TemplateResponse(
        request,
        "_shared/sessions_table_partial.html",
        {"stopped_rows": rows, "page_info": page_info},
    )


# ── Portfolio partials ───────────────────────────────────────────────────────


@router.get("/partials/portfolio", response_class=HTMLResponse)
async def portfolio_partial(
    request: Request,
    store: Annotated[TrackingStore, Depends(get_store)],
    clients: Annotated[DashboardServices, Depends(get_services)],
) -> HTMLResponse:
    """HTMX partial: portfolio positions table."""
    data = await fetch_portfolio_data(store, clients=clients)
    return get_templates(request).TemplateResponse(
        request,
        "_portfolio/positions_partial.html",
        portfolio_context(data),
    )


@router.get("/partials/portfolio/calendar", response_class=HTMLResponse)
async def portfolio_calendar_partial(
    request: Request,
    store: Annotated[TrackingStore, Depends(get_store)],
    clients: Annotated[DashboardServices, Depends(get_services)],
    month: str = "",
    sid: str = "",
) -> HTMLResponse:
    """HTMX partial: daily P&L calendar with an overall/per-session switcher."""
    cal = await build_portfolio_calendar(store, clients, month=month, sid=sid)
    return get_templates(request).TemplateResponse(
        request, "_shared/pnl_calendar.html", {"cal": cal}
    )


# ── Activity partials ───────────────────────────────────────────────────────


@router.get("/partials/activity/orders", response_class=HTMLResponse)
async def activity_orders_partial(
    request: Request,
    store: Annotated[TrackingStore, Depends(get_store)],
    page: int = 1,
    per_page: PerPage = DEFAULT_PAGE_SIZE,
) -> HTMLResponse:
    """HTMX partial: activity orders table with pagination."""
    total = await store.count_all_orders()
    page_info = PageInfo.validated(page, per_page, total)
    orders = await store.get_all_orders(limit=page_info.per_page, offset=page_info.offset)
    return get_templates(request).TemplateResponse(
        request,
        "_activity/orders_partial.html",
        {
            "order_rows": format_order_rows(orders, include_strategy=True),
            "order_page_info": page_info,
        },
    )


@router.get("/partials/activity/fills", response_class=HTMLResponse)
async def activity_fills_partial(
    request: Request,
    store: Annotated[TrackingStore, Depends(get_store)],
    page: int = 1,
    per_page: PerPage = DEFAULT_PAGE_SIZE,
) -> HTMLResponse:
    """HTMX partial: activity fills table with pagination."""
    total = await store.count_all_fill_events()
    page_info = PageInfo.validated(page, per_page, total)
    fills = await store.get_all_fill_events(limit=page_info.per_page, offset=page_info.offset)
    return get_templates(request).TemplateResponse(
        request,
        "_activity/fills_partial.html",
        {
            "fill_rows": await activity_fill_rows(store, fills),
            "fill_page_info": page_info,
        },
    )


# ── Tools partials ──────────────────────────────────────────────────────────


@router.get("/partials/tools/recent", response_class=HTMLResponse)
async def tools_recent_partial(
    request: Request,
    store: Annotated[TrackingStore, Depends(get_store)],
    page: int = 1,
    per_page: PerPage = DEFAULT_PAGE_SIZE,
    tool_name: str = "",
    status: str = "",
) -> HTMLResponse:
    """HTMX partial: recent tool calls table with pagination."""
    recent = await recent_tool_calls_context(
        store, tool_name=tool_name, status=status, page=page, per_page=per_page
    )
    return get_templates(request).TemplateResponse(request, "_tools/recent_partial.html", recent)


@router.get("/partials/tools/catalog", response_class=HTMLResponse)
async def tools_catalog_partial(
    request: Request,
    tools: Annotated[FastMCP | None, Depends(get_tool_catalog)],
    store: Annotated[TrackingStore, Depends(get_store)],
) -> HTMLResponse:
    """HTMX partial: tool catalog table with usage metrics."""
    return get_templates(request).TemplateResponse(
        request,
        "_tools/catalog_partial.html",
        await tool_catalog_context(tools, store),
    )


@router.get("/partials/tools/subagents", response_class=HTMLResponse)
async def tools_subagents_partial(
    request: Request,
    store: Annotated[TrackingStore, Depends(get_store)],
) -> HTMLResponse:
    """HTMX partial: per-subagent usage rollup over the catalog window."""
    return get_templates(request).TemplateResponse(
        request,
        "_tools/subagents_partial.html",
        await subagent_usage_context(store),
    )


# ── Session partials (detail page) ──────────────────────────────────────────


@router.get("/partials/sessions/{session_id}/header", response_class=HTMLResponse)
async def session_header_partial(
    request: Request,
    session_id: str,
    store: Annotated[TrackingStore, Depends(get_store)],
    clients: Annotated[DashboardServices, Depends(get_services)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> HTMLResponse:
    """HTMX partial: session header + metrics + account summary."""
    session = await store.get_session(session_id)
    if not session:
        return HTMLResponse("")

    header = await load_session_header(store, session, settings, clients)
    return get_templates(request).TemplateResponse(request, "_session/header.html", header.context)


@router.get("/partials/sessions/{session_id}/cycles", response_class=HTMLResponse)
async def session_cycles_partial(
    request: Request,
    session_id: str,
    store: Annotated[TrackingStore, Depends(get_store)],
    page: int = 1,
    per_page: PerPage = DEFAULT_PAGE_SIZE,
) -> HTMLResponse:
    """HTMX partial: cycles table with pagination."""
    cycles_page = await fetch_cycles_page(store, session_id, page=page, per_page=per_page)

    return get_templates(request).TemplateResponse(
        request,
        "_session/cycles_table.html",
        {
            "cycle_rows": cycles_page.cycle_rows,
            "session_id": session_id,
            "cycle_page_info": cycles_page.page_info,
        },
    )


@router.get("/partials/sessions/{session_id}/orders", response_class=HTMLResponse)
async def session_orders_partial(
    request: Request,
    session_id: str,
    store: Annotated[TrackingStore, Depends(get_store)],
    page: int = 1,
    per_page: PerPage = DEFAULT_PAGE_SIZE,
) -> HTMLResponse:
    """HTMX partial: session orders table (open + history) with pagination."""
    pending, journal = await asyncio.gather(
        store.get_pending_session_orders(session_id),
        load_trade_journal(store, session_id),
    )
    # The full history (orders newest-first) feeds the position-effect replay;
    # slice it for the visible page rather than re-querying or re-counting.
    total = len(journal.orders)
    page_info = PageInfo.validated(page, per_page, total)
    actions = replay_trades(journal).actions
    orders = journal.orders[page_info.offset : page_info.offset + page_info.per_page]
    return get_templates(request).TemplateResponse(
        request,
        "_session/orders.html",
        {
            "session_orders": format_order_rows(orders, actions=actions),
            "open_orders": format_open_order_rows(pending, actions=actions),
            "session_id": session_id,
            "page_info": page_info,
            "order_total": total,
        },
    )


@router.get("/partials/sessions/{session_id}/fills", response_class=HTMLResponse)
async def session_fills_partial(
    request: Request,
    session_id: str,
    store: Annotated[TrackingStore, Depends(get_store)],
    page: int = 1,
    per_page: PerPage = DEFAULT_PAGE_SIZE,
) -> HTMLResponse:
    """HTMX partial: session fill events table with pagination."""
    journal = await load_trade_journal(store, session_id)
    total = len(journal.fills)
    page_info = PageInfo.validated(page, per_page, total)
    newest_first = journal.fills[::-1]
    fills = newest_first[page_info.offset : page_info.offset + page_info.per_page]
    # Fills inherit their parent order's position effect, keyed by order_id.
    actions = replay_trades(journal).actions
    return get_templates(request).TemplateResponse(
        request,
        "_session/fills.html",
        {
            "fill_rows": format_fill_rows(fills, actions=actions),
            "session_id": session_id,
            "fill_page_info": page_info,
            "fill_total": total,
        },
    )


@router.get("/partials/sessions/{session_id}/settlements", response_class=HTMLResponse)
async def session_settlements_partial(
    request: Request,
    session_id: str,
    store: Annotated[TrackingStore, Depends(get_store)],
    page: int = 1,
    per_page: PerPage = DEFAULT_PAGE_SIZE,
) -> HTMLResponse:
    """HTMX partial: session settlement records with pagination."""
    total = await store.count_session_settlements(session_id)
    page_info = PageInfo.validated(page, per_page, total)
    settlements = await store.get_session_settlements(
        session_id, limit=page_info.per_page, offset=page_info.offset
    )
    return get_templates(request).TemplateResponse(
        request,
        "_session/settlements.html",
        {
            "settlement_rows": format_settlement_rows(settlements),
            "session_id": session_id,
            "settlement_page_info": page_info,
            "settlement_total": total,
        },
    )


@router.get("/partials/sessions/{session_id}/trades", response_class=HTMLResponse)
async def session_trades_partial(
    request: Request,
    session_id: str,
    store: Annotated[TrackingStore, Depends(get_store)],
) -> HTMLResponse:
    """HTMX partial: matched round-trip trades."""
    rts = replay_trades(await load_trade_journal(store, session_id)).round_trips
    trade_rows = format_round_trip_rows(rts)
    return get_templates(request).TemplateResponse(
        request,
        "_session/trades.html",
        {
            "trade_rows": trade_rows,
            "symbol_rows": format_symbol_attribution(rts),
        },
    )


@router.get("/partials/sessions/{session_id}/forecasts", response_class=HTMLResponse)
async def session_forecasts_partial(
    request: Request,
    session_id: str,
    store: Annotated[TrackingStore, Depends(get_store)],
) -> HTMLResponse:
    """HTMX partial: the probabilities recorded on the session's buys, scored."""
    forecasts, buys_without_number, latest = await asyncio.gather(
        store.get_forecasts(session_id),
        store.count_buys_without_number(session_id),
        store.list_cycles(limit=1, session_id=session_id),
    )
    # A scripted session runs no model.
    current_model = next((c.model for c in latest if c.harness != AgentHarnessType.SCRIPTED), None)
    return get_templates(request).TemplateResponse(
        request,
        "_session/forecasts.html",
        format_forecasts(
            forecasts, buys_without_number=buys_without_number, current_model=current_model
        ),
    )


@router.get("/partials/sessions/{session_id}/calendar", response_class=HTMLResponse)
async def session_calendar_partial(
    request: Request,
    session_id: str,
    store: Annotated[TrackingStore, Depends(get_store)],
    clients: Annotated[DashboardServices, Depends(get_services)],
    month: str = "",
) -> HTMLResponse:
    """HTMX partial: day-by-day P&L calendar for one session."""
    session = await store.get_session(session_id)
    if session is None:
        return HTMLResponse("")
    cal = await build_session_calendar(
        store,
        clients,
        session,
        month=month,
        cal_url=f"/partials/sessions/{session_id}/calendar",
    )
    return get_templates(request).TemplateResponse(
        request, "_shared/pnl_calendar.html", {"cal": cal}
    )


@router.get("/partials/sessions/{session_id}/positions", response_class=HTMLResponse)
async def session_positions_partial(
    request: Request,
    session_id: str,
    store: Annotated[TrackingStore, Depends(get_store)],
    clients: Annotated[DashboardServices, Depends(get_services)],
) -> HTMLResponse:
    """HTMX partial: live virtual positions for this strategy."""
    position_rows: list[dict[str, Any]] = []
    closed_position_rows: list[dict[str, Any]] = []
    session = await store.get_session(session_id)
    if session is not None:
        position_rows, closed = await asyncio.gather(
            fetch_enriched_position_rows(
                store,
                session_id,
                session.market_types,
                clients=clients,
            ),
            store.get_closed_positions(session_id),
        )
        closed_position_rows = [closed_position_to_row(r) for r in closed]

    return get_templates(request).TemplateResponse(
        request,
        "_session/positions.html",
        {
            "position_rows": position_rows,
            "closed_position_rows": closed_position_rows,
        },
    )


@router.get("/partials/sessions/{session_id}/notes", response_class=HTMLResponse)
async def session_notes_partial(
    request: Request,
    session_id: str,
    store: Annotated[TrackingStore, Depends(get_store)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> HTMLResponse:
    """HTMX partial: agent notes with archived-version counts."""
    session, notes, history_counts = await asyncio.gather(
        store.get_session(session_id),
        store.get_notes(session_id),
        store.get_note_history_counts(session_id),
    )
    live_keys = {n.key for n in notes}
    deleted_note_keys = sorted(k for k in history_counts if k not in live_keys)
    strategy = (
        await load_strategy_if_present(session.strategy_name, settings)
        if session and session.strategy_name
        else None
    )
    budget = effective_notes_budget(settings, strategy.max_notes_chars if strategy else None)
    total = sum(len(n.content) for n in notes)
    return get_templates(request).TemplateResponse(
        request,
        "_session/notes.html",
        {
            "notes": notes,
            "history_counts": history_counts,
            "deleted_note_keys": deleted_note_keys,
            "notes_total_chars": f"{total:,}",
            "notes_over_budget": total > budget,
            "notes_budget": f"{budget:,}",
            "session_id": session_id,
        },
    )


@router.get("/partials/sessions/{session_id}/note-history", response_class=HTMLResponse)
async def session_note_history_partial(
    request: Request,
    session_id: str,
    key: str,
    store: Annotated[TrackingStore, Depends(get_store)],
) -> HTMLResponse:
    """HTMX partial: archived versions of one note, newest first."""
    entries = await store.get_note_history(session_id, key, limit=20)
    counts = await store.get_note_history_counts(session_id)
    return get_templates(request).TemplateResponse(
        request,
        "_session/note_history.html",
        {"entries": entries, "total": counts.get(key, 0)},
    )


@router.get("/partials/sessions/{session_id}/messages", response_class=HTMLResponse)
async def session_messages_partial(
    request: Request,
    session_id: str,
    store: Annotated[TrackingStore, Depends(get_store)],
    page: int = 1,
    per_page: PerPage = DEFAULT_PAGE_SIZE,
) -> HTMLResponse:
    """HTMX partial: operator messages."""
    total = await store.count_operator_messages(session_id)
    page_info = PageInfo.validated(page, per_page, total)
    messages = await store.get_operator_messages(
        session_id, limit=page_info.per_page, offset=page_info.offset
    )
    return get_templates(request).TemplateResponse(
        request,
        "_session/messages.html",
        {
            "session_id": session_id,
            "operator_messages": messages,
            "operator_message_total": total,
            "msg_page_info": page_info,
        },
    )


@router.get("/partials/sessions/{session_id}/feedback", response_class=HTMLResponse)
async def session_feedback_partial(
    request: Request,
    session_id: str,
    store: Annotated[TrackingStore, Depends(get_store)],
    page: int = 1,
    per_page: PerPage = DEFAULT_PAGE_SIZE,
) -> HTMLResponse:
    """HTMX partial: agent feedback."""
    total = await store.count_feedback(session_id)
    page_info = PageInfo.validated(page, per_page, total)
    feedback = await store.get_feedback(
        session_id, limit=page_info.per_page, offset=page_info.offset
    )
    return get_templates(request).TemplateResponse(
        request,
        "_session/feedback.html",
        {
            "session_id": session_id,
            "feedback_rows": feedback,
            "feedback_total": total,
            "feedback_page_info": page_info,
        },
    )


@router.get("/partials/sessions/{session_id}/dreams", response_class=HTMLResponse)
async def session_dreams_partial(
    request: Request,
    session_id: str,
    store: Annotated[TrackingStore, Depends(get_store)],
    page: int = 1,
    per_page: PerPage = DEFAULT_PAGE_SIZE,
) -> HTMLResponse:
    """HTMX partial: dreams table with pagination."""

    total = await store.count_session_dreams(session_id)
    page_info = PageInfo.validated(page, per_page, total)
    dreams = await store.get_session_dreams(
        session_id, limit=page_info.per_page, offset=page_info.offset
    )
    cycle_numbers = await store.get_cycle_number_map(
        session_id, cycle_ids={d["cycle_id"] for d in dreams}
    )
    dream_rows = build_dream_rows(dreams, total, cycle_numbers, offset=page_info.offset)
    return get_templates(request).TemplateResponse(
        request,
        "_session/dreams.html",
        {
            "session_id": session_id,
            "dream_rows": dream_rows,
            "dream_total": total,
            "dream_page_info": page_info,
        },
    )


@router.get("/partials/sessions/{session_id}/dream-screens", response_class=HTMLResponse)
async def session_dream_screens_partial(
    request: Request,
    session_id: str,
    store: Annotated[TrackingStore, Depends(get_store)],
    page: int = 1,
    per_page: PerPage = DEFAULT_PAGE_SIZE,
) -> HTMLResponse:
    """HTMX partial: dream screens table with pagination."""
    total = await store.count_session_dream_screens(session_id)
    page_info = PageInfo.validated(page, per_page, total)
    screen_rows = await store.get_session_dream_screens(
        session_id, limit=page_info.per_page, offset=page_info.offset
    )
    return get_templates(request).TemplateResponse(
        request,
        "_session/dream_screens.html",
        {
            "session_id": session_id,
            "screen_rows": screen_rows,
            "screen_total": total,
            "screen_page_info": page_info,
        },
    )


@router.get("/partials/sessions/{session_id}/memory", response_class=HTMLResponse)
async def session_memory_partial(
    request: Request,
    session_id: str,
    store: Annotated[TrackingStore, Depends(get_store)],
    page: int = 1,
    per_page: PerPage = DEFAULT_PAGE_SIZE,
) -> HTMLResponse:
    """HTMX partial: running memory with pagination."""
    running_memory, history_total = await asyncio.gather(
        store.get_running_memory(session_id),
        store.count_running_memory_history(session_id),
    )
    page_info = PageInfo.validated(page, per_page, history_total)
    history = await store.get_running_memory_history(
        session_id, limit=page_info.per_page, offset=page_info.offset
    )
    return get_templates(request).TemplateResponse(
        request,
        "_session/memory.html",
        {
            "session_id": session_id,
            "running_memory": running_memory,
            "memory_history": history,
            "memory_history_total": history_total,
            "memory_page_info": page_info,
        },
    )


@router.get("/partials/sessions/{session_id}/risk", response_class=HTMLResponse)
async def session_risk_partial(
    request: Request,
    session_id: str,
    store: Annotated[TrackingStore, Depends(get_store)],
    clients: Annotated[DashboardServices, Depends(get_services)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> HTMLResponse:
    """HTMX partial: risk utilization + effective limits."""
    session = await store.get_session(session_id)
    if not session:
        return HTMLResponse("")

    cycles = await store.list_cycles(limit=1, session_id=session_id)

    positions_unavailable = False
    try:
        positions = await fetch_enriched_positions(
            store,
            session_id,
            session.market_types,
            clients=clients,
        )
    except Exception:
        logger.warning("risk_positions_fetch_failed", session_id=session_id, exc_info=True)
        positions = []
        positions_unavailable = True

    risk_data = await prepare_risk_data(
        store,
        session_id,
        cycles,
        positions,
        next_cycle=await next_cycle_limits(store, session, settings, clients.brokers),
        restricted_symbols=list(settings.portfolio_risk.restricted_symbols),
    )

    return get_templates(request).TemplateResponse(
        request,
        "_session/risk.html",
        {**risk_data, "positions_unavailable": positions_unavailable},
    )


@router.get("/partials/sessions/{session_id}/output", response_class=HTMLResponse)
async def session_output_partial(
    request: Request,
    session_id: str,
    store: Annotated[TrackingStore, Depends(get_store)],
    have: str = "",
) -> HTMLResponse:
    """HTMX partial: latest cycle output + inline watcher.

    ``have`` names the finished cycle whose log the client already shows; while it
    is still the latest, the log goes out as an empty preserved shell the client
    fills with its own node.
    """
    session, cycles = await asyncio.gather(
        store.get_session(session_id),
        store.list_cycles(limit=1, session_id=session_id),
    )
    output = await session_output_context(
        store, session_id, cycles[0] if cycles else None, have=have
    )
    return get_templates(request).TemplateResponse(
        request,
        "_session/output.html",
        {
            **output,
            "session_status": session.status.value if session else "",
        },
    )


# ── Cycle partials ───────────────────────────────────────────────────────────


@router.get("/partials/cycles/{cycle_id}/header", response_class=HTMLResponse)
async def cycle_header_partial(
    request: Request,
    cycle_id: str,
    store: Annotated[TrackingStore, Depends(get_store)],
) -> HTMLResponse:
    """HTMX partial: cycle header + metrics."""
    cycle = await store.get_cycle(cycle_id)
    if not cycle:
        return HTMLResponse("")
    return get_templates(request).TemplateResponse(
        request,
        "_cycle/header.html",
        await cycle_header_context(store, cycle),
    )


@router.get("/partials/cycles/{cycle_id}/orders", response_class=HTMLResponse)
async def cycle_orders_partial(
    request: Request,
    cycle_id: str,
    store: Annotated[TrackingStore, Depends(get_store)],
    page: int = 1,
    per_page: PerPage = DEFAULT_PAGE_SIZE,
) -> HTMLResponse:
    """HTMX partial: cycle orders table with pagination."""
    total = await store.count_orders(cycle_id)
    page_info = PageInfo.validated(page, per_page, total)
    orders = await store.get_orders(cycle_id, limit=page_info.per_page, offset=page_info.offset)
    return get_templates(request).TemplateResponse(
        request,
        "_cycle/orders.html",
        {
            "order_rows": format_order_rows(orders, include_limit=True, time_fmt="%H:%M:%S"),
            "cycle_id": cycle_id,
            "order_page_info": page_info,
        },
    )


@router.get("/partials/cycles/{cycle_id}/tool-calls", response_class=HTMLResponse)
async def cycle_tool_calls_partial(
    request: Request,
    cycle_id: str,
    store: Annotated[TrackingStore, Depends(get_store)],
    page: int = 1,
    per_page: PerPage = DEFAULT_PAGE_SIZE,
) -> HTMLResponse:
    """HTMX partial: tool calls table with pagination."""
    total = await store.count_tool_calls(cycle_id, role=AgentRole.AGENT)
    page_info = PageInfo.validated(page, per_page, total)
    tool_calls = await store.get_tool_calls(
        cycle_id, role=AgentRole.AGENT, limit=page_info.per_page, offset=page_info.offset
    )
    return get_templates(request).TemplateResponse(
        request,
        "_cycle/tool_calls.html",
        {
            "tool_call_rows": format_tool_call_rows(tool_calls),
            "cycle_id": cycle_id,
            "tc_page_info": page_info,
        },
    )


@router.get("/partials/cycles/{cycle_id}/output", response_class=HTMLResponse)
async def cycle_output_partial(
    request: Request,
    cycle_id: str,
    store: Annotated[TrackingStore, Depends(get_store)],
) -> HTMLResponse:
    """HTMX partial: cycle output (always static)."""
    cycle = await store.get_cycle(cycle_id)
    output_html = await render_run_log(store, cycle.id, empty="No output") if cycle else ""

    return get_templates(request).TemplateResponse(
        request,
        "_cycle/output.html",
        {
            "output_html": output_html,
        },
    )


@router.get("/partials/cycles/{cycle_id}/structured", response_class=HTMLResponse)
async def cycle_structured_partial(
    request: Request,
    cycle_id: str,
    store: Annotated[TrackingStore, Depends(get_store)],
) -> HTMLResponse:
    """HTMX partial: structured output summary + inline watcher."""
    cycle = await store.get_cycle(cycle_id)
    return get_templates(request).TemplateResponse(
        request,
        "_cycle/structured.html",
        await cycle_structured_context(store, cycle_id, cycle),
    )


# ── Watcher & check partials ─────────────────────────────────────────────────


@router.get("/partials/watchers/{watcher_id}/header", response_class=HTMLResponse)
async def watcher_header_partial(
    request: Request,
    watcher_id: str,
    store: Annotated[TrackingStore, Depends(get_store)],
) -> HTMLResponse:
    """HTMX partial: watcher header (status + stats)."""
    watcher = await store.get_watcher(watcher_id)
    if not watcher:
        return HTMLResponse("")
    return get_templates(request).TemplateResponse(
        request,
        "_watcher/header.html",
        await watcher_header_context(store, watcher),
    )


@router.get("/partials/dreams/{dream_id}/header", response_class=HTMLResponse)
async def dream_header_partial(
    request: Request,
    dream_id: str,
    store: Annotated[TrackingStore, Depends(get_store)],
) -> HTMLResponse:
    """HTMX partial: dream header + metrics."""
    dream = await store.get_dream(dream_id)
    if not dream:
        return HTMLResponse("")
    after_cycle = await store.get_cycle_number(dream["session_id"], dream["cycle_id"])
    return get_templates(request).TemplateResponse(
        request,
        "_dream/header.html",
        dream_header_context(dream, after_cycle),
    )


@router.get("/partials/dreams/{dream_id}/output", response_class=HTMLResponse)
async def dream_output_partial(
    request: Request,
    dream_id: str,
    store: Annotated[TrackingStore, Depends(get_store)],
) -> HTMLResponse:
    """HTMX partial: dream output + tool calls."""
    dream = await store.get_dream(dream_id)
    if not dream:
        return HTMLResponse("")
    return get_templates(request).TemplateResponse(
        request,
        "_dream/output.html",
        await dream_output_context(store, dream),
    )


@router.get("/partials/watchers/{watcher_id}/checks", response_class=HTMLResponse)
async def watcher_checks_partial(
    request: Request,
    watcher_id: str,
    store: Annotated[TrackingStore, Depends(get_store)],
) -> HTMLResponse:
    """HTMX partial: watcher checks table."""
    watcher = await store.get_watcher(watcher_id)
    if not watcher:
        return HTMLResponse("")
    watcher_checks = format_watcher_checks(await store.get_watcher_checks(watcher_id))
    return get_templates(request).TemplateResponse(
        request,
        "_watcher/checks_table.html",
        {
            "watcher": watcher,
            "watcher_checks": watcher_checks,
        },
    )


@router.get("/partials/watcher-checks/{check_id}/header", response_class=HTMLResponse)
async def watcher_check_header_partial(
    request: Request,
    check_id: str,
    store: Annotated[TrackingStore, Depends(get_store)],
) -> HTMLResponse:
    """HTMX partial: watcher check header."""
    check = await store.get_watcher_check(check_id)
    if not check:
        return HTMLResponse("")
    return get_templates(request).TemplateResponse(
        request,
        "_watcher_check/header.html",
        await watcher_check_header_context(store, check),
    )


@router.get("/partials/watcher-checks/{check_id}/tool-calls", response_class=HTMLResponse)
async def watcher_check_tool_calls_partial(
    request: Request,
    check_id: str,
    store: Annotated[TrackingStore, Depends(get_store)],
    page: int = 1,
    per_page: PerPage = DEFAULT_PAGE_SIZE,
) -> HTMLResponse:
    """HTMX partial: watcher check tool calls with pagination."""
    check = await store.get_watcher_check(check_id)
    if not check:
        return HTMLResponse("")
    total = await store.count_tool_calls_by_run(check_id)
    page_info = PageInfo.validated(page, per_page, total)
    tool_calls = await store.get_tool_calls_by_run(
        check_id,
        limit=page_info.per_page,
        offset=page_info.offset,
    )
    return get_templates(request).TemplateResponse(
        request,
        "_watcher_check/tool_calls.html",
        {
            "check": check,
            "tool_call_rows": format_tool_call_rows(tool_calls),
            "tc_page_info": page_info,
        },
    )

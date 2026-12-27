"""Full-page route handlers (sessions, session detail, cycle, watcher, tools, logs)."""

import asyncio
import json
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import FileResponse, HTMLResponse
from fastmcp import FastMCP

from printer.agents.background.ops_monitor import has_reviewable_sessions, ops_harness
from printer.config import Settings
from printer.core.manager import StrategyManager
from printer.core.readiness import model_sign_ins
from printer.core.strategy import strategy_catalog
from printer.dashboard.deps import (
    DashboardServices,
    dashboard_state,
    get_manager,
    get_services,
    get_settings,
    get_store,
    get_tool_catalog,
)
from printer.dashboard.formatters import (
    fmt_duration_ms,
    memory_diff_lines,
)
from printer.dashboard.log_reader import LEVEL_ORDER, matches_filter, read_tail, render_log_html
from printer.dashboard.routes._attention import build_attention
from printer.dashboard.routes._calendar import build_portfolio_calendar
from printer.dashboard.routes._data import (
    DEFAULT_PAGE_SIZE,
    CyclesPage,
    PageInfo,
    build_session_rows,
    build_summary,
    cycle_identity,
    fetch_cycles_page,
    fetch_live_metrics_batch,
    fetch_portfolio_data,
    fetch_session_tab_counts,
    get_templates,
    home_figures,
    list_all_tools,
    list_summary_sessions,
    portfolio_context,
    render_cycle_output,
    render_run_log,
    split_sessions,
    trade_prediction,
)
from printer.dashboard.routes._dreamers import dream_header_context
from printer.dashboard.routes._formatting import (
    format_order_rows,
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
    next_ops_run_label,
)
from printer.dashboard.routes._runs import build_runs_context
from printer.dashboard.routes._session_header import load_session_header
from printer.dashboard.routes._setup import (
    FIRST_STRATEGY,
    build_setup,
    resume_confirms,
    start_cards,
)
from printer.support.types import AgentRole, KalshiVenue
from printer.tracking.models import AgentRunStatus
from printer.tracking.store import TrackingStore

router = APIRouter()


@router.get("/", response_class=HTMLResponse)
async def sessions_page(
    request: Request,
    store: Annotated[TrackingStore, Depends(get_store)],
    clients: Annotated[DashboardServices, Depends(get_services)],
    settings: Annotated[Settings, Depends(get_settings)],
    manager: Annotated[StrategyManager, Depends(get_manager)],
) -> HTMLResponse:
    """Sessions overview page."""

    # One live pricing pass serves the summary and the table's first page.
    sessions = await list_summary_sessions(store)
    live, stopped, page_info = split_sessions(sessions, 1, DEFAULT_PAGE_SIZE)
    figures = await home_figures(
        store, sessions, await fetch_live_metrics_batch(store, sessions, clients)
    )
    # One bulk pass builds both groups' rows.
    rows = await build_session_rows(
        store,
        [*live, *stopped],
        figures,
        resume_confirms=await resume_confirms(settings, stopped),
    )
    summary = await build_summary(store, sessions, figures)
    now = datetime.now(UTC)
    setup = await build_setup(settings, manager, store)
    attention, catalog = await asyncio.gather(
        build_attention(store, manager.credentials, now),
        asyncio.to_thread(
            strategy_catalog, trading_mode=settings.trading_mode, models=settings.models
        ),
    )
    cards = start_cards(settings, catalog.strategies, setup.signed_in, manager.refused_keys)
    return get_templates(request).TemplateResponse(
        request,
        "sessions.html",
        {
            "live_rows": rows[: len(live)],
            "stopped_rows": rows[len(live) :],
            "page_info": page_info,
            "stopped_total": page_info.total,
            "has_sessions": bool(sessions),
            "shows_prediction": trade_prediction(sessions),
            "summary": summary,
            "attention": attention,
            "start_cards": cards,
            "skipped_strategies": catalog.skipped,
            "setup": setup,
            "first_start": next((c for c in cards if c.strategy.name == FIRST_STRATEGY), None),
        },
    )


@router.get("/portfolio", response_class=HTMLResponse)
async def portfolio_page(
    request: Request,
    store: Annotated[TrackingStore, Depends(get_store)],
    clients: Annotated[DashboardServices, Depends(get_services)],
) -> HTMLResponse:
    """Portfolio overview — all positions across strategies."""
    data, cal = await asyncio.gather(
        fetch_portfolio_data(store, clients=clients),
        build_portfolio_calendar(store, clients),
    )
    return get_templates(request).TemplateResponse(
        request,
        "portfolio.html",
        {
            **portfolio_context(data),
            "cal": cal,
        },
    )


@router.get("/activity", response_class=HTMLResponse)
async def activity_page(
    request: Request,
    store: Annotated[TrackingStore, Depends(get_store)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> HTMLResponse:
    """Activity overview — recent orders and fills across all strategies."""
    order_total, fill_total, orders, fills = await asyncio.gather(
        store.count_all_orders(),
        store.count_all_fill_events(),
        store.get_all_orders(limit=DEFAULT_PAGE_SIZE),
        store.get_all_fill_events(limit=DEFAULT_PAGE_SIZE),
    )
    simulated = settings.kalshi_venue is KalshiVenue.SIMULATED
    sessions = await store.list_sessions(limit=None) if simulated else []
    order_page = PageInfo(page=1, per_page=DEFAULT_PAGE_SIZE, total=order_total)
    fill_page = PageInfo(page=1, per_page=DEFAULT_PAGE_SIZE, total=fill_total)
    return get_templates(request).TemplateResponse(
        request,
        "activity.html",
        {
            "order_rows": format_order_rows(orders, include_strategy=True),
            "order_page_info": order_page,
            "fill_rows": await activity_fill_rows(store, fills),
            "fill_page_info": fill_page,
            "shows_prediction": trade_prediction(sessions),
        },
    )


@router.get("/sessions/{session_id}", response_class=HTMLResponse)
async def session_detail_page(
    request: Request,
    session_id: str,
    store: Annotated[TrackingStore, Depends(get_store)],
    clients: Annotated[DashboardServices, Depends(get_services)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> HTMLResponse:
    """Session detail page.

    Renders the shell: header, equity chart, agent output, the default
    (cycles) tab, and count-only tab labels. Every other tab is a lazy
    container that loads from its partial endpoint client-side.
    """
    session = await store.get_session(session_id)
    if not session:
        raise HTTPException(404, detail="Session not found")

    async def _cycles_and_output() -> tuple[CyclesPage, dict[str, Any]]:
        cycles_page = await fetch_cycles_page(store, session_id)
        cycles = cycles_page.cycles
        latest = cycles[-1] if cycles else None
        return cycles_page, await session_output_context(store, session_id, latest)

    # The header awaits broker HTTP; the cycle and output reads overlap it.
    header, (cycles_page, output), tab_counts = await asyncio.gather(
        load_session_header(store, session, settings, clients),
        _cycles_and_output(),
        fetch_session_tab_counts(store, session_id),
    )

    predicts = trade_prediction([session])
    return get_templates(request).TemplateResponse(
        request,
        "session.html",
        {
            **header.context,
            "shows_prediction": predicts,
            "show_settlements": predicts or bool(header.journal.settlements),
            # Prices on Kalshi's demo exchange are no market's opinion to score against.
            "show_forecasts": (
                predicts
                and settings.kalshi_venue is not KalshiVenue.DEMO
                and await store.has_forecasts(session_id)
            ),
            "cycle_rows": cycles_page.cycle_rows,
            "cycle_page_info": cycles_page.page_info,
            # Tab-label counts; the partials' oob labels keep them fresh. The
            # header supplies the orders and positions.
            "fill_total": len(header.journal.fills),
            "settlement_total": len(header.journal.settlements),
            "trade_total": len(header.round_trips),
            "closed_position_total": tab_counts.closed_positions,
            "notes_total": tab_counts.notes,
            "operator_message_total": tab_counts.operator_messages,
            "feedback_total": tab_counts.feedback,
            "dream_total": tab_counts.dreams,
            "memory_history_total": tab_counts.memory_history,
            **output,
        },
    )


@router.get("/cycles/{cycle_id}", response_class=HTMLResponse)
async def cycle_detail_page(
    request: Request,
    cycle_id: str,
    store: Annotated[TrackingStore, Depends(get_store)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> HTMLResponse:
    """Cycle detail page."""
    cycle = await store.get_cycle(cycle_id)
    if not cycle:
        raise HTTPException(404, detail="Cycle not found")

    orders = await store.get_orders(cycle.id, limit=DEFAULT_PAGE_SIZE)
    tool_calls = await store.get_tool_calls(cycle.id, role=AgentRole.AGENT, limit=DEFAULT_PAGE_SIZE)
    tc_total = await store.count_tool_calls(cycle.id, role=AgentRole.AGENT)

    header, structured, identity = await asyncio.gather(
        cycle_header_context(store, cycle),
        cycle_structured_context(store, cycle_id, cycle),
        cycle_identity(store, cycle),
    )
    simulated = settings.kalshi_venue is KalshiVenue.SIMULATED
    session = await store.get_session(cycle.session_id) if simulated else None

    # Output — stream live for a running cycle, static once completed.
    rendered = await render_cycle_output(store, cycle)
    output_html = rendered.html or "No output"
    running_id = rendered.running_id

    return get_templates(request).TemplateResponse(
        request,
        "cycle.html",
        {
            **header,
            "cycle_id": cycle.id,
            "shows_prediction": session is not None and trade_prediction([session]),
            "order_rows": format_order_rows(orders, include_limit=True, time_fmt="%H:%M:%S"),
            "order_page_info": PageInfo(
                page=1, per_page=DEFAULT_PAGE_SIZE, total=header["order_count"]
            ),
            "tool_call_rows": format_tool_call_rows(tool_calls),
            "tc_page_info": PageInfo(page=1, per_page=DEFAULT_PAGE_SIZE, total=tc_total),
            "output_html": output_html,
            "running_id": running_id,
            "prompt_text": cycle.prompt or "No prompt stored",
            **structured,
            **identity,
        },
    )


@router.get("/dreams/{dream_id}", response_class=HTMLResponse)
async def dream_detail_page(
    request: Request,
    dream_id: str,
    store: Annotated[TrackingStore, Depends(get_store)],
) -> HTMLResponse:
    """Dream detail page."""
    dream = await store.get_dream(dream_id)
    if not dream:
        raise HTTPException(404, detail="Dream not found")

    output, session, after_cycle = await asyncio.gather(
        dream_output_context(store, dream),
        store.get_session(dream["session_id"]),
        store.get_cycle_number(dream["session_id"], dream["cycle_id"]),
    )

    return get_templates(request).TemplateResponse(
        request,
        "dream.html",
        {**output, **dream_header_context(dream, after_cycle), "session": session},
    )


async def _sleep_agent_detail(
    request: Request,
    *,
    entity: Mapping[str, Any],
    role: AgentRole,
    template: str,
    store: TrackingStore,
    extra: Mapping[str, Any] | None = None,
) -> HTMLResponse:
    """Shared renderer for light dream and dream screen detail pages."""
    session = await store.get_session(entity["session_id"])
    run_id = entity["id"]

    output_html, tool_calls = await asyncio.gather(
        render_run_log(store, run_id),
        store.get_tool_calls(entity["cycle_id"], role=role, run_id=run_id),
    )

    dur = fmt_duration_ms(entity.get("duration_ms"))

    return get_templates(request).TemplateResponse(
        request,
        template,
        {
            "entry": entity,
            "session": session,
            "output_html": output_html,
            "tool_calls": tool_calls,
            "duration": dur,
            "prompt_text": entity.get("prompt") or "",
            **(extra or {}),
        },
    )


@router.get("/light-dreams/{entry_id}", response_class=HTMLResponse)
async def light_dream_detail_page(
    request: Request,
    entry_id: str,
    store: Annotated[TrackingStore, Depends(get_store)],
) -> HTMLResponse:
    """Light dream detail page — shows reasoning, tool calls, and memory output."""
    entry = await store.get_running_memory_entry(entry_id)
    if not entry:
        raise HTTPException(404, detail="Light dream entry not found")
    prev = await store.get_prev_running_memory_entry(entry)
    extra: dict[str, Any] = {
        "memory_diff": memory_diff_lines(prev["content"], entry["content"]) if prev else None,
        "prev_cycle_number": prev["cycle_number"] if prev else None,
    }
    return await _sleep_agent_detail(
        request,
        entity=entry,
        role=AgentRole.LIGHT_DREAMER,
        template="light_dream.html",
        store=store,
        extra=extra,
    )


@router.get("/dream-screens/{screen_id}", response_class=HTMLResponse)
async def dream_screen_detail_page(
    request: Request,
    screen_id: str,
    store: Annotated[TrackingStore, Depends(get_store)],
) -> HTMLResponse:
    """Dream screen detail page — shows the screen's reasoning and tool calls."""
    screen = await store.get_dream_screen(screen_id)
    if not screen:
        raise HTTPException(404, detail="Dream screen not found")
    return await _sleep_agent_detail(
        request,
        entity=screen,
        role=AgentRole.DREAMER_SCREEN,
        template="dream_screen.html",
        store=store,
    )


@router.get("/watchers/{watcher_id}", response_class=HTMLResponse)
async def watcher_detail_page(
    request: Request,
    watcher_id: str,
    store: Annotated[TrackingStore, Depends(get_store)],
) -> HTMLResponse:
    """Watcher detail page."""
    watcher = await store.get_watcher(watcher_id)
    if not watcher:
        raise HTTPException(404, detail="Watcher not found")

    cycle = await store.get_cycle(watcher["cycle_id"])
    session = await store.get_session(watcher["session_id"]) if watcher["session_id"] else None

    # Cycle number for breadcrumb
    cycle_num = await store.get_cycle_number(session.id, watcher["cycle_id"]) if session else None

    header = await watcher_header_context(store, watcher)
    watcher_checks = format_watcher_checks(await store.get_watcher_checks(watcher_id))

    return get_templates(request).TemplateResponse(
        request,
        "watcher.html",
        {
            **header,
            "cycle": cycle,
            "session": session,
            "cycle_num": cycle_num,
            "watcher_checks": watcher_checks,
        },
    )


@router.get("/watcher-checks/{check_id}", response_class=HTMLResponse)
async def watcher_check_detail_page(
    request: Request,
    check_id: str,
    store: Annotated[TrackingStore, Depends(get_store)],
) -> HTMLResponse:
    """Watcher check detail page."""
    check = await store.get_watcher_check(check_id)
    if not check:
        raise HTTPException(404, detail="Watcher check not found")

    watcher = await store.get_watcher(check["watcher_id"])
    cycle = await store.get_cycle(watcher["cycle_id"]) if watcher else None
    session = (
        await store.get_session(watcher["session_id"])
        if watcher and watcher["session_id"]
        else None
    )

    # Cycle number for breadcrumb
    cycle_num = None
    if session and watcher:
        cycle_num = await store.get_cycle_number(session.id, watcher["cycle_id"])

    header, tool_calls, output_html = await asyncio.gather(
        watcher_check_header_context(store, check),
        store.get_tool_calls_by_run(check_id, limit=DEFAULT_PAGE_SIZE),
        render_run_log(store, check_id),
    )

    return get_templates(request).TemplateResponse(
        request,
        "watcher_check.html",
        {
            **header,
            "watcher": watcher,
            "cycle": cycle,
            "session": session,
            "cycle_num": cycle_num,
            "output_html": output_html,
            "tool_call_rows": format_tool_call_rows(tool_calls),
            "tc_page_info": PageInfo(page=1, per_page=DEFAULT_PAGE_SIZE, total=header["tc_total"]),
            "prompt_text": check.get("prompt") or "",
        },
    )


@router.get("/tools", response_class=HTMLResponse)
async def tools_page(
    request: Request,
    tools: Annotated[FastMCP | None, Depends(get_tool_catalog)],
    store: Annotated[TrackingStore, Depends(get_store)],
    tool_name: str = "",
    status: str = "",
    tab: str = "",
) -> HTMLResponse:
    """MCP tool reference with usage metrics."""
    catalog, recent, subagents = await asyncio.gather(
        tool_catalog_context(tools, store),
        recent_tool_calls_context(store, tool_name=tool_name, status=status),
        subagent_usage_context(store),
    )
    return get_templates(request).TemplateResponse(
        request,
        "tools.html",
        {
            **catalog,
            **recent,
            **subagents,
            "recent_active": bool(
                recent["tool_name_filter"] or recent["status_filter"] or tab == "recent"
            ),
            "subagents_active": tab == "subagents",
        },
    )


@router.get("/api/tools")
async def tools_api(
    tools: Annotated[FastMCP | None, Depends(get_tool_catalog)],
) -> Response:
    """Raw JSON tool schemas."""
    raw = await list_all_tools(tools)
    content = json.dumps(raw, indent=2)
    return Response(content=content, media_type="application/json")


@router.get("/logs", response_class=HTMLResponse)
async def logs_page(
    request: Request,
    level: str = "info",
    strategy: str = "",
    component: str = "",
    event: str = "",
) -> HTMLResponse:
    """Log viewer page — shows recent logs with live streaming."""

    log_path = dashboard_state(request.app).log_path
    entries, file_pos = await asyncio.to_thread(read_tail, log_path, max_lines=2000)

    min_level = LEVEL_ORDER.get(level, 1)
    filtered = [e for e in entries if matches_filter(e, min_level, strategy, component, event)]

    # Unique strategies/components/events from ALL entries for filter dropdowns
    strategies = sorted({e.strategy for e in entries if e.strategy})
    components = sorted({e.component for e in entries if e.component})
    # Only include structlog events (snake_case identifiers, no spaces)
    events = sorted({e.event for e in entries if e.event and " " not in e.event})

    rendered = [render_log_html(e) for e in filtered]

    return get_templates(request).TemplateResponse(
        request,
        "logs.html",
        {
            "rendered_entries": rendered,
            "file_pos": file_pos,
            "level": level,
            "strategy": strategy,
            "component": component,
            "event": event,
            "strategies": strategies,
            "components": components,
            "events": events,
            "levels": [k for k in LEVEL_ORDER if k != "critical"],
        },
    )


@router.get("/logs/raw", response_model=None)
async def logs_raw(request: Request) -> FileResponse | Response:
    """Serve the raw log file as plain text."""

    log_path = dashboard_state(request.app).log_path
    if not log_path.exists():
        return Response(content="", media_type="text/plain")
    return FileResponse(log_path, media_type="text/plain")


# ── Runs ─────────────────────────────────────────────────────────────────


@router.get("/runs/{run_id}", response_class=HTMLResponse)
async def run_detail_page(
    request: Request,
    run_id: str,
    store: Annotated[TrackingStore, Depends(get_store)],
) -> HTMLResponse:
    """Generic detail page for any agent_runs row.

    Works across all agent types using only the universal data every run has:
    prompt, output events, tool calls, status, duration. Type-specific pages
    (``/cycles/{id}``, ``/dreams/{id}``, etc.) remain as richer overrides; this
    is the universal fallback and direct-link target.
    """
    run = await store.get_agent_run(run_id)
    if run is None:
        raise HTTPException(404, detail="Run not found")

    is_running = run["status"] == AgentRunStatus.RUNNING
    header, tc_total, tool_calls = await asyncio.gather(
        run_header_context(store, run),
        store.count_tool_calls_by_run(run_id),
        store.get_tool_calls_by_run(run_id, limit=DEFAULT_PAGE_SIZE),
    )
    # Skip static pre-render when streaming — SSE populates from seq 0.
    output_html = "" if is_running else await render_run_log(store, run_id)

    exposed_tools_raw = run.get("exposed_tools")
    exposed_tools = json.loads(exposed_tools_raw) if exposed_tools_raw else None

    return get_templates(request).TemplateResponse(
        request,
        "runs_detail.html",
        {
            **header,
            "streaming": is_running,
            "output_html": output_html,
            "prompt_text": run.get("prompt") or "No prompt stored",
            "tool_call_rows": format_tool_call_rows(tool_calls),
            "tc_page_info": PageInfo(page=1, per_page=DEFAULT_PAGE_SIZE, total=tc_total),
            "exposed_tools": exposed_tools,
        },
    )


@router.get("/runs", response_class=HTMLResponse)
async def runs_page(
    request: Request,
    store: Annotated[TrackingStore, Depends(get_store)],
    agent_type: str = "",
    session_id: str = "",
) -> HTMLResponse:
    """List all agent runs across the system (cycles, watchers, dreams, ops)."""
    context = await build_runs_context(
        store,
        page=1,
        per_page=DEFAULT_PAGE_SIZE,
        agent_type=agent_type,
        session_id=session_id,
    )
    return get_templates(request).TemplateResponse(request, "runs.html", context)


# ── Ops monitor ──────────────────────────────────────────────────────────


@router.get("/ops", response_class=HTMLResponse)
async def ops_page(
    request: Request,
    store: Annotated[TrackingStore, Depends(get_store)],
    settings: Annotated[Settings, Depends(get_settings)],
    manager: Annotated[StrategyManager, Depends(get_manager)],
    show: str = "open",
) -> HTMLResponse:
    """Ops page — accounts, findings (open unless ``show=all``), agent feedback, monitor runs."""

    now = datetime.now(UTC)
    runs_total, runs, attempts, reviewable, findings_ctx, feedback_ctx = await asyncio.gather(
        store.count_ops_runs(),
        store.get_ops_runs(limit=DEFAULT_PAGE_SIZE),
        store.get_recent_ops_run_attempts(),
        has_reviewable_sessions(store),
        findings_context(store, show=show, page=1, per_page=DEFAULT_PAGE_SIZE),
        # ``show`` is the findings filter; feedback always opens on its queue.
        feedback_context(store, show="open", page=1, per_page=DEFAULT_PAGE_SIZE),
    )
    signed_in = await model_sign_ins(
        settings, manager.credentials, manager.openai_auth, manager.claude_code, fresh=False
    )
    # Off, the next review is one started by hand.
    harness = ops_harness(settings, signed_in, scheduled=settings.ops_monitor_enabled)
    next_label, next_degraded = next_ops_run_label(
        attempts,
        settings.ops_monitor_interval_hours,
        enabled=settings.ops_monitor_enabled,
        reviewable=reviewable,
        signed_in=harness is not None,
    )

    return get_templates(request).TemplateResponse(
        request,
        "ops.html",
        {
            "providers": manager_account_rows(manager, settings, now),
            "runs": build_ops_run_rows(runs),
            "runs_page_info": PageInfo(page=1, per_page=DEFAULT_PAGE_SIZE, total=runs_total),
            **findings_ctx,
            **feedback_ctx,
            "interval_hours": settings.ops_monitor_interval_hours,
            "next_run_label": next_label,
            "next_run_degraded": next_degraded,
        },
    )


@router.get("/ops/findings/{finding_id}", response_class=HTMLResponse)
async def ops_finding_page(
    request: Request,
    finding_id: str,
    store: Annotated[TrackingStore, Depends(get_store)],
) -> HTMLResponse:
    """Single ops finding — full text, evidence, and outcome controls."""

    row = await store.get_ops_finding(finding_id)
    if row is None:
        raise HTTPException(404, detail="Finding not found")
    return get_templates(request).TemplateResponse(
        request, "ops_finding.html", {"f": build_ops_finding_rows([row])[0]}
    )


@router.get("/ops/{run_id}", response_class=HTMLResponse)
async def ops_run_detail(
    request: Request,
    run_id: str,
    store: Annotated[TrackingStore, Depends(get_store)],
) -> HTMLResponse:
    """Ops run detail page — assessment, findings, agent output."""

    run = await store.get_ops_run(run_id)
    if not run:
        raise HTTPException(404, detail="Ops run not found")

    # Stream live for a running ops run (SSE fills from scratch), static once done.
    is_running = run["status"] == AgentRunStatus.RUNNING
    header = await ops_run_header_context(store, run)
    output_html = "" if is_running else await render_run_log(store, run_id)

    return get_templates(request).TemplateResponse(
        request,
        "ops_detail.html",
        {
            **header,
            "output_html": output_html,
            "running_id": run["id"] if is_running else None,
            "prompt_text": run.get("prompt") or "",
        },
    )

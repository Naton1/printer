"""Template contexts for fragments rendered twice: inside their page, and alone
when the page refreshes them. The page and its partial both build a fragment's
context here, so a field only one of them supplied can't be missing from the other."""

import asyncio
from datetime import UTC, datetime, timedelta
from typing import Any

from fastmcp import FastMCP

from printer.agents.subagents import SUBAGENTS
from printer.dashboard.formatters import (
    agent_type_label,
    fmt_decimal,
    fmt_duration,
    fmt_duration_ms,
    fmt_pnl,
)
from printer.dashboard.routes._data import (
    CATALOG_STATS_WINDOW_DAYS,
    DEFAULT_PAGE_SIZE,
    PageInfo,
    RenderedOutput,
    build_cycle_context_map,
    cycle_when,
    fetch_cycle_realized_pnl,
    list_all_tools,
    parse_structured,
    render_cycle_output,
    render_run_log,
)
from printer.dashboard.routes._dreamers import prepare_session_dream_data
from printer.dashboard.routes._formatting import (
    enrich_for_catalog,
    format_fill_rows,
    format_subagent_usage_rows,
    format_tool_call_rows,
    format_tool_catalog_rows,
    parse_status_filter,
    watcher_check_result,
)
from printer.dashboard.routes._ops import build_ops_finding_rows
from printer.dashboard.routes._runs import fmt_run_cost, format_result_pretty
from printer.dashboard.routes._watchers import (
    parse_optimizer_plan,
    prepare_advisor_run,
    prepare_cycle_watcher_data,
    prepare_session_watcher_data,
    watcher_duration,
)
from printer.support.types import AgentRole
from printer.tracking.models import (
    AgentRunRow,
    Cycle,
    CycleStatus,
    DreamRow,
    FillEvent,
    OpsRunRow,
    WatcherCheckRow,
    WatcherRowFull,
)
from printer.tracking.store import TrackingStore

# ── Sessions and cycles ──────────────────────────────────────────────────────


async def session_output_context(
    store: TrackingStore, session_id: str, latest: Cycle | None, *, have: str = ""
) -> dict[str, Any]:
    """The session's output panel: the latest cycle's report and log, its live
    watcher and the latest dream.

    ``have`` names the finished cycle whose log the client already shows; while
    it is still *latest*, the log goes out as an empty preserved shell.
    """
    log_kept = latest is not None and latest.id == have and latest.status is not CycleStatus.RUNNING
    rendered = (
        await render_cycle_output(store, latest)
        if latest is not None and not log_kept
        else RenderedOutput(html="", running_id=None)
    )
    watchers, dreams = await asyncio.gather(
        store.get_active_watchers(session_id),
        store.get_session_dreams(session_id, limit=1),
    )
    latest_cycle_id = latest.id if latest is not None else ""
    return {
        "structured": parse_structured(latest.structured_output) if latest is not None else {},
        "output_html": rendered.html,
        "latest_running_id": rendered.running_id,
        "latest_cycle_id": latest_cycle_id,
        "log_kept": log_kept,
        "session_id": session_id,
        **await prepare_session_watcher_data(store, watchers),
        **prepare_session_dream_data(dreams[0] if dreams else None, latest_cycle_id),
    }


async def cycle_header_context(store: TrackingStore, cycle: Cycle) -> dict[str, Any]:
    """The cycle header: status, timing, P&L, orders, LLM cost and end equity."""
    order_count, snapshots, pnl, run = await asyncio.gather(
        store.count_orders(cycle.id),
        store.get_portfolio_snapshots(cycle_id=cycle.id),
        fetch_cycle_realized_pnl(store, cycle),
        store.get_agent_run(cycle.id),  # a cycle's own agent run shares its id
    )
    return {
        "cycle": cycle,
        "pnl": fmt_pnl(pnl),
        "order_count": order_count,
        "duration": fmt_duration(cycle.started_at, cycle.ended_at),
        "cost": fmt_run_cost(run["cost_usd"] if run is not None else None),
        "cost_billed": run is not None and run["billed"],
        "equity": fmt_decimal(snapshots[0].equity) if snapshots else "—",
        **cycle_when(cycle, datetime.now(UTC)),
    }


async def cycle_structured_context(
    store: TrackingStore, cycle_id: str, cycle: Cycle | None
) -> dict[str, Any]:
    """The cycle's report summary and the watcher it set."""
    return {
        "structured": parse_structured(cycle.structured_output if cycle else None),
        **await prepare_cycle_watcher_data(store, cycle_id),
    }


# ── Runs ─────────────────────────────────────────────────────────────────────


async def run_header_context(store: TrackingStore, run: AgentRunRow) -> dict[str, Any]:
    """A run's status header and result block."""
    session = await store.get_session(run["session_id"]) if run["session_id"] else None
    return {
        "run": run,
        "run_id": run["id"],
        "run_short": run["id"][:8],
        "session": session,
        "type_label": agent_type_label(run["agent_type"]),
        "duration": fmt_duration_ms(run.get("duration_ms")),
        "result_pretty": format_result_pretty(run.get("result_json")),
    }


async def ops_run_header_context(store: TrackingStore, run: OpsRunRow) -> dict[str, Any]:
    """An ops run's status header, assessment and findings."""
    findings = await store.get_ops_run_findings(run["id"])
    return {
        "run": run,
        "run_duration": fmt_duration_ms(run.get("duration_ms")),
        "findings": build_ops_finding_rows(findings),
    }


async def dream_output_context(store: TrackingStore, dream: DreamRow) -> dict[str, Any]:
    """A dream's log, tool calls and prompt."""
    output_html, tool_calls = await asyncio.gather(
        render_run_log(store, dream["id"]),
        store.get_tool_calls(dream["cycle_id"], role=AgentRole.DREAMER, run_id=dream["id"]),
    )
    return {
        "dream": dream,
        "dream_output_html": output_html,
        "tool_calls": tool_calls,
        "prompt_text": dream.get("prompt") or "",
    }


# ── Watchers ─────────────────────────────────────────────────────────────────


async def watcher_header_context(store: TrackingStore, watcher: WatcherRowFull) -> dict[str, Any]:
    """A watcher's status, check stats and fast-path plan."""
    return {
        "watcher": watcher,
        "watcher_stats": await store.get_watcher_check_stats([watcher["id"]]),
        "watcher_duration": watcher_duration(watcher),
        "optimizer_plan": parse_optimizer_plan(watcher["triggers_json"]),
    }


async def watcher_check_header_context(
    store: TrackingStore, check: WatcherCheckRow
) -> dict[str, Any]:
    """A watcher check's result, tool-call count and advisor verdict."""
    tc_total, advisor_run = await asyncio.gather(
        store.count_tool_calls_by_run(check["id"]),
        prepare_advisor_run(store, check["id"]),
    )
    return {
        "check": check,
        "check_result": watcher_check_result(check["status"]),
        "tc_total": tc_total,
        "advisor_run": advisor_run,
    }


# ── Tools and activity ───────────────────────────────────────────────────────


async def tool_catalog_context(server: FastMCP | None, store: TrackingStore) -> dict[str, Any]:
    """The tool catalog tab, with each tool's usage over the stats window."""
    since = datetime.now(UTC) - timedelta(days=CATALOG_STATS_WINDOW_DAYS)
    raw, usage_stats_list = await asyncio.gather(
        list_all_tools(server), store.get_tool_usage_stats(since=since)
    )
    usage_stats = {s["tool_name"]: s for s in usage_stats_list}
    tools = format_tool_catalog_rows(enrich_for_catalog(raw), usage_stats)
    return {
        "tools": tools,
        "tool_count": len(tools),
        "tool_options": sorted(t["name"] for t in raw),
        "catalog_stats_window_days": CATALOG_STATS_WINDOW_DAYS,
    }


async def recent_tool_calls_context(
    store: TrackingStore,
    *,
    tool_name: str,
    status: str,
    page: int = 1,
    per_page: int = DEFAULT_PAGE_SIZE,
) -> dict[str, Any]:
    """The recent tool calls tab: one page, filtered by tool and status."""
    tool_filter = tool_name.strip() or None
    errors_only, refused_only, status_filter = parse_status_filter(status)
    total = await store.count_all_tool_calls(
        tool_name=tool_filter, errors_only=errors_only, refused_only=refused_only
    )
    page_info = PageInfo.validated(page, per_page, total)
    calls = await store.get_all_tool_calls(
        limit=page_info.per_page,
        offset=page_info.offset,
        tool_name=tool_filter,
        errors_only=errors_only,
        refused_only=refused_only,
    )
    cycle_map = await build_cycle_context_map(store, [tc.cycle_id for tc in calls if tc.cycle_id])
    return {
        "tc_rows": format_tool_call_rows(calls, cycle_map=cycle_map),
        "tc_page_info": page_info,
        "tool_name_filter": tool_filter or "",
        "status_filter": status_filter,
    }


async def subagent_usage_context(store: TrackingStore) -> dict[str, Any]:
    """The subagents tab: each registered subagent's usage over the stats window."""
    since = datetime.now(UTC) - timedelta(days=CATALOG_STATS_WINDOW_DAYS)
    stats, breakdown = await asyncio.gather(
        store.get_subagent_usage_stats(since=since),
        store.get_subagent_strategy_breakdown(since=since),
    )
    registered = [(s.name, s.description, s.roles) for s in SUBAGENTS]
    rows = format_subagent_usage_rows(registered, stats, breakdown)
    return {
        "subagent_rows": rows,
        "subagent_active_count": len({r["name"] for r in rows if r["is_active"]}),
        "subagent_total_count": len(SUBAGENTS),
        "catalog_stats_window_days": CATALOG_STATS_WINDOW_DAYS,
    }


async def activity_fill_rows(store: TrackingStore, fills: list[FillEvent]) -> list[dict[str, Any]]:
    """Fill rows across sessions, each labelled with its session's strategy."""
    sessions = await store.get_sessions_bulk(list({f.session_id for f in fills}))
    strategy_map = {s.id: s.strategy_name or "—" for s in sessions}
    return format_fill_rows(fills, strategy_map=strategy_map)

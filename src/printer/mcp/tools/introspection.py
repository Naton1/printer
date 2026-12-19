"""Introspection tools — cycle prompts, tool calls, events, and past reviews."""

import asyncio
from typing import Annotated

from fastmcp.exceptions import ToolError
from fastmcp.server.context import Context
from pydantic import Field

from printer.mcp.auth import LOCAL_READ, tool_spec
from printer.mcp.responses import (
    PAGE_BUDGET_CHARS,
    CycleEventEntry,
    CycleEventList,
    CycleOutput,
    ReviewEntry,
    ReviewHistoryList,
    RoundTripDetail,
    RoundTripDetailPage,
    ToolCallDetail,
    ToolCallEntry,
    ToolCallList,
    take_within_budget,
)
from printer.mcp.state import BaseServerState, get_state
from printer.mcp.tools.history import SYMBOL_FILTER_DESCRIPTION, fetch_round_trips
from printer.support.types import AgentRole
from printer.support.utils import ZERO, pnl_pct, symbols_list
from printer.tracking.models import AgentRunStatus, EventType, OrderLog

# ── Introspection Tools (dreamer + general) ──────────────────────────────
# Soft-deadline enforcement (refusing gathering tools once a dream run must
# finalize) lives in DeadlineMiddleware — it covers every tool uniformly.

# More headroom than PAGE_BUDGET_CHARS: entries are already 500-char capped,
# and 35k would add paging to the limit=50 default that fits comfortably today.
_TOOL_CALLS_BUDGET_CHARS = 45_000


@tool_spec(LOCAL_READ, role=AgentRole.DREAMER)
async def get_cycle_prompt(
    cycle_number: Annotated[int, Field(description="Cycle number to inspect (1 = first)", ge=1)],
    max_chars: Annotated[
        int, Field(description="Maximum characters to return", ge=1000, le=200000)
    ] = 50000,
    offset: Annotated[int, Field(description="Character offset for pagination", ge=0)] = 0,
    ctx: Context | None = None,
) -> CycleOutput:
    """Get the full prompt (system rules + cycle context) that was sent to the agent.

    Shows what information and instructions the agent received at the start of a cycle.
    Includes strategy mandate, risk limits, market rules, positions, account state,
    previous cycle output, performance metrics, and notes.
    """
    state = get_state(ctx)
    if not state.session_id:
        raise ToolError("No session context")
    cycle_id = await state.tracker.get_cycle_id_by_number(state.session_id, cycle_number)
    if cycle_id is None:
        raise ToolError(f"Cycle {cycle_number} not found")
    full_text = await state.tracker.get_cycle_prompt(cycle_id) or ""
    total_chars = len(full_text)
    sliced = full_text[offset : offset + max_chars]
    return CycleOutput(
        cycle_number=cycle_number,
        total_chars=total_chars,
        offset=offset,
        content=sliced,
        truncated=offset + max_chars < total_chars,
    )


@tool_spec(LOCAL_READ, role=AgentRole.DREAMER)
async def get_cycle_tool_calls(
    cycle_number: Annotated[int, Field(description="Cycle number to inspect (1 = first)", ge=1)],
    limit: Annotated[int, Field(description="Max tool calls to return", ge=1, le=200)] = 50,
    offset: Annotated[int, Field(description="Number of tool calls to skip", ge=0)] = 0,
    ctx: Context | None = None,
) -> ToolCallList:
    """Get MCP tool calls for a cycle — server-side tools only.

    Only includes calls to tools served by this MCP server (trading, data,
    research tools). Does NOT include the agent runtime's built-in tools —
    use get_cycle_events with event_type='tool_call' to see those.

    Args and results are truncated to 500 chars. Use get_tool_call with an
    `id` from the results to get the full untruncated content. subagent_name
    names the subagent that made a call ("" for the agent itself); from_script
    marks calls a workspace script made rather than the agent's own turn.

    Responses are size-bounded: fewer than `limit` entries with
    has_more=true means the page was cut short — continue from
    offset + len(tool_calls).
    """
    state: BaseServerState = get_state(ctx)
    if not state.session_id:
        raise ToolError("No session context")
    cycle_id = await state.tracker.get_cycle_id_by_number(state.session_id, cycle_number)
    if cycle_id is None:
        raise ToolError(f"Cycle {cycle_number} not found")
    records, total = await asyncio.gather(
        state.tracker.get_tool_calls(
            cycle_id, role=AgentRole.AGENT, limit=limit + 1, offset=offset
        ),
        state.tracker.count_tool_calls(cycle_id, role=AgentRole.AGENT),
    )
    has_more = len(records) > limit
    records = records[:limit]
    entries = [
        ToolCallEntry(
            id=r.id,
            tool_name=r.tool_name,
            args=r.args_json[:500],
            result_preview=(r.result_text or "")[:500],
            duration_ms=r.duration_ms,
            error=r.error,
            subagent_name=r.subagent_name,
            from_script=r.from_script,
        )
        for r in records
    ]
    entries, truncated = take_within_budget(entries, _TOOL_CALLS_BUDGET_CHARS)
    return ToolCallList(
        cycle_number=cycle_number,
        tool_calls=entries,
        total=total,
        offset=offset,
        has_more=has_more or truncated,
    )


@tool_spec(LOCAL_READ, role=AgentRole.DREAMER)
async def get_tool_call(
    tool_call_id: Annotated[str, Field(description="The `id` from get_cycle_tool_calls")],
    ctx: Context | None = None,
) -> ToolCallDetail:
    """Get the full untruncated content of a single MCP tool call.

    Use after get_cycle_tool_calls to inspect a specific call's full args and result.
    subagent_name and from_script attribute the call as in get_cycle_tool_calls;
    refused and benign mark a designed outcome rather than a failure — a run-limit
    refusal, or an expected result like a position lookup while flat.
    """
    state: BaseServerState = get_state(ctx)
    if not state.session_id:
        raise ToolError("No session context")
    if tool_call_id.startswith(("toolu_", "call_", "fc_")):
        # A provider tool-use id from get_cycle_events, not this tool's id
        # space — those events (including runtime built-ins with no MCP row)
        # are only reachable through get_cycle_events itself.
        raise ToolError(
            f"{tool_call_id} is a runtime event id, not a tool call id from "
            "get_cycle_tool_calls. Fetch that event at full fidelity with "
            "get_cycle_events(cycle_number, seq=<its seq>, max_content_chars=0)."
        )
    record = await state.tracker.get_tool_call_by_id(tool_call_id)
    if record is None or record.cycle_id is None:
        raise ToolError(f"Tool call {tool_call_id} not found")
    # Verify the tool call belongs to this session
    cycle_map = await state.tracker.get_cycle_number_map(
        state.session_id, cycle_ids={record.cycle_id}
    )
    if record.cycle_id not in cycle_map:
        raise ToolError(f"Tool call {tool_call_id} not found")
    return ToolCallDetail(
        id=record.id,
        tool_name=record.tool_name,
        args=record.args_json,
        result=record.result_text or "",
        duration_ms=record.duration_ms,
        error=record.error,
        timestamp=record.timestamp.isoformat(),
        subagent_name=record.subagent_name,
        from_script=record.from_script,
        refused=record.refused,
        benign=record.benign,
    )


@tool_spec(LOCAL_READ, role=AgentRole.DREAMER)
async def get_round_trip_analysis(
    symbol: Annotated[
        str | None,
        Field(description=SYMBOL_FILTER_DESCRIPTION),
    ] = None,
    limit: Annotated[int, Field(description="Max round trips to return", ge=1, le=200)] = 50,
    offset: Annotated[int, Field(description="Number of round trips to skip", ge=0)] = 0,
    ctx: Context | None = None,
) -> RoundTripDetailPage:
    """Get completed round trips with entry/exit cycle numbers for correlation.

    Like get_trade_history but includes which cycle number each entry/exit
    occurred in, so you can drill into the agent's reasoning at those points.

    Responses are size-bounded: fewer than `limit` entries with has_more=true
    means the page was cut short — continue from offset + len(round_trips).
    """
    state: BaseServerState = get_state(ctx)
    if not state.session_id:
        raise ToolError("No session context")
    merged, orders = await fetch_round_trips(state.tracker, state.session_id, symbols_list(symbol))

    # Collect only the cycle IDs referenced by orders involved in round trips
    needed_cycle_ids = {o.cycle_id for o in orders if o.cycle_id}
    cycle_number_map = await state.tracker.get_cycle_number_map(
        state.session_id, cycle_ids=needed_cycle_ids
    )

    order_by_id = {o.order_id: o for o in orders}

    def order_cycle(order: OrderLog | None) -> int | None:
        return cycle_number_map.get(order.cycle_id) if order else None

    # Sort and sum from source Decimals before stringifying
    merged.sort(key=lambda pair: pair[0].pnl, reverse=True)
    total_pnl = sum((rt.pnl for rt, _ in merged), ZERO)
    page = merged[offset : offset + limit]

    details: list[RoundTripDetail] = []
    for rt, exit_type in page:
        entry_order = order_by_id.get(rt.entry_order_id) if rt.entry_order_id else None
        exit_order = order_by_id.get(rt.exit_order_id) if rt.exit_order_id else None
        details.append(
            RoundTripDetail(
                symbol=rt.symbol,
                qty=rt.qty,
                entry_price=rt.entry_price,
                exit_price=rt.exit_price,
                pnl=rt.pnl,
                pnl_pct=pnl_pct(rt.pnl, rt.qty, rt.entry_price),
                entry_cycle=order_cycle(entry_order),
                exit_cycle=order_cycle(exit_order),
                exit_type=exit_type,
                entry_thesis=entry_order.thesis if entry_order else None,
                entry_invalidation=entry_order.invalidation if entry_order else None,
            )
        )
    details, _ = take_within_budget(details, PAGE_BUDGET_CHARS)
    return RoundTripDetailPage(
        round_trips=details,
        total=len(merged),
        offset=offset,
        # Against the returned page, not the requested limit — a budget-cut
        # page must still report more remaining.
        has_more=offset + len(details) < len(merged),
        total_pnl=total_pnl,
    )


# Per-event content ceiling — bounds a single call's payload; the cumulative
# read budget (ToolBudget.char_limit) bounds the run.
_MAX_EVENT_CONTENT_CHARS = 50_000


@tool_spec(LOCAL_READ, role=AgentRole.DREAMER)
async def get_cycle_events(
    cycle_number: Annotated[int, Field(description="Cycle number to inspect (1 = first)", ge=1)],
    event_type: Annotated[
        EventType | None,
        Field(description="Filter by event type"),
    ] = None,
    tool_name: Annotated[
        str | None, Field(description="Filter to events for this tool (e.g. 'get_stock_quote')")
    ] = None,
    search: Annotated[
        str | None, Field(description="Return only blocks whose content contains this string")
    ] = None,
    seq: Annotated[
        int | None, Field(description="Fetch a specific event by its sequence number", ge=0)
    ] = None,
    max_content_chars: Annotated[
        int,
        Field(
            description="Max chars per event content. Large events are truncated with a marker "
            "showing original size. Pass 0 with seq to fetch that one event at "
            f"full fidelity (without seq, 0 means the {_MAX_EVENT_CONTENT_CHARS} max)",
            ge=0,
            le=_MAX_EVENT_CONTENT_CHARS,
        ),
    ] = 1500,
    limit: Annotated[int, Field(description="Max events to return", ge=1, le=100)] = 10,
    offset: Annotated[int, Field(description="Number of events to skip", ge=0)] = 0,
    ctx: Context | None = None,
) -> CycleEventList:
    """Get typed events from a cycle — thinking, text, tool calls, results.

    Each event is a complete block: the agent's full thinking text, a tool call
    with its arguments, a tool result, etc. Filter by type to focus on what
    matters (e.g. event_type='thinking' for thinking summaries, 'text' for the
    agent's own narration between tool calls).

    Use 'search' to find events mentioning specific terms (e.g. 'stop-loss').
    Use seq to fetch a specific event (e.g. to get full content of a
    truncated result).
    """
    state: BaseServerState = get_state(ctx)
    if not state.session_id:
        raise ToolError("No session context")
    # Full-content mode is scoped to a single event — un-truncated bulk paging
    # is how one review run ingested an entire session history.
    if max_content_chars == 0 and seq is None:
        max_content_chars = _MAX_EVENT_CONTENT_CHARS
    cycle_id = await state.tracker.get_cycle_id_by_number(state.session_id, cycle_number)
    if cycle_id is None:
        raise ToolError(f"Cycle {cycle_number} not found")
    rows, total = await state.tracker.get_event_blocks(
        cycle_id,
        event_types=[event_type] if event_type else None,
        tool_name=tool_name,
        search=search,
        limit=limit,
        offset=offset,
        seq=seq,
    )
    entries: list[CycleEventEntry] = []
    for r in rows:
        raw = r["content"]
        total_chars = len(raw)
        if max_content_chars > 0 and total_chars > max_content_chars:
            content = raw[:max_content_chars] + f"\n...[truncated from {total_chars} chars]"
        else:
            content = raw
        entries.append(
            CycleEventEntry(
                seq=r["seq"],
                event_type=r["event_type"],
                timestamp=r["timestamp"],
                content=content,
                total_chars=total_chars,
                tool_name=r["tool_name"],
                tool_call_id=r["tool_call_id"],
            )
        )
    return CycleEventList(
        events=entries,
        total=total,
        has_more=offset + limit < total,
    )


@tool_spec(LOCAL_READ, role=AgentRole.DREAMER)
async def get_previous_reviews(
    limit: Annotated[int, Field(description="Max reviews to return", ge=1, le=50)] = 10,
    offset: Annotated[int, Field(description="Number of reviews to skip", ge=0)] = 0,
    ctx: Context | None = None,
) -> ReviewHistoryList:
    """Get findings from your previous review sessions.

    Check what was already identified before repeating the same analysis.
    Each entry includes the assessment, specific findings, and the cycle the
    review followed (`after_cycle`). Responses are size-bounded: fewer than
    `limit` reviews with has_more=true means the page was cut short —
    continue from offset + len(reviews).
    """
    from printer.agents.sleep.dreamer import parse_learnings_json

    state: BaseServerState = get_state(ctx)
    if not state.session_id:
        raise ToolError("No session context")
    dreams, total = await asyncio.gather(
        state.tracker.get_session_dreams(
            state.session_id, status=AgentRunStatus.COMPLETED, limit=limit + 1, offset=offset
        ),
        state.tracker.count_session_dreams(state.session_id, status=AgentRunStatus.COMPLETED),
    )
    has_more = len(dreams) > limit
    dreams = dreams[:limit]
    cycle_numbers = await state.tracker.get_cycle_number_map(
        state.session_id, cycle_ids={d["cycle_id"] for d in dreams}
    )
    entries = [
        ReviewEntry(
            assessment=d.get("assessment") or "",
            learnings=parse_learnings_json(d.get("learnings_json")),
            after_cycle=cycle_numbers.get(d["cycle_id"]),
            started_at=d.get("started_at", ""),
        )
        for d in dreams
    ]
    entries, truncated = take_within_budget(entries, PAGE_BUDGET_CHARS)
    return ReviewHistoryList(reviews=entries, total=total, has_more=has_more or truncated)

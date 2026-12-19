"""Registries for the shared MCP tools, plus cross-cutting tools.

Tool implementations live in the sibling modules (notes, history, orders,
introspection); this module assembles them into the COMMON_TOOLS registration
set and the per-role tool-name tuples, and defines query_database and
get_current_time.
"""

import asyncio
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Annotated, Any
from zoneinfo import ZoneInfo

from pydantic import Field

from printer.mcp.auth import CORE_TAG, LOCAL_READ, tool_spec
from printer.mcp.responses import CurrentTime
from printer.mcp.tools.history import (
    get_cycle_history,
    get_portfolio_history,
    get_session_metrics,
    get_trade_history,
    search_history,
)
from printer.mcp.tools.introspection import (
    get_cycle_events,
    get_cycle_prompt,
    get_cycle_tool_calls,
    get_previous_reviews,
    get_round_trip_analysis,
    get_tool_call,
)
from printer.mcp.tools.notes import (
    delete_note,
    get_note,
    get_notes,
    get_running_memory,
    save_note,
    send_feedback,
)
from printer.mcp.tools.orders import (
    cancel_all_orders,
    cancel_order,
    get_fill_history,
    get_order,
    get_orders,
    get_portfolio,
    get_positions,
)
from printer.mcp.tools.research.web_fetch import fetch_webpage
from printer.support.types import AgentRole, MarketType

# Tools the dreamer is allowed to call (read-only introspection + notes + web research).
# Defined via function references so renames cause import errors, not silent breakage.
DREAMER_TOOLS: tuple[str, ...] = tuple(
    fn.__name__
    for fn in [
        get_session_metrics,
        get_trade_history,
        get_portfolio_history,
        get_cycle_history,
        get_cycle_prompt,
        get_cycle_tool_calls,
        get_tool_call,
        get_cycle_events,
        get_round_trip_analysis,
        get_fill_history,
        get_orders,
        get_notes,
        get_note,
        get_running_memory,
        get_previous_reviews,
        search_history,
        fetch_webpage,
    ]
)

# Tools available to the introspection subagent — read-only access to session
# history, cycle details, and trade analysis.  Listed explicitly (not aliased
# from DREAMER_TOOLS) so changes to one don't silently affect the other.
INTROSPECTION_TOOLS: tuple[str, ...] = tuple(
    fn.__name__
    for fn in [
        get_session_metrics,
        get_trade_history,
        get_portfolio_history,
        get_cycle_history,
        get_cycle_prompt,
        get_cycle_tool_calls,
        get_tool_call,
        get_cycle_events,
        get_round_trip_analysis,
        get_fill_history,
        get_orders,
        get_order,
        get_notes,
        get_note,
        get_running_memory,
        get_previous_reviews,
        search_history,
        fetch_webpage,
    ]
)

# Subset of dreamer tools for the dream screen — enough to assess recent
# activity without deep tool-call inspection, history, or research tools.
SCREEN_TOOLS: tuple[str, ...] = tuple(
    fn.__name__
    for fn in [
        get_session_metrics,
        get_cycle_history,
        get_cycle_events,
        get_orders,
        get_round_trip_analysis,
        get_notes,
        get_note,
        get_running_memory,
        get_previous_reviews,
    ]
)

# Light dream tools — cycle observation, context, and performance tracking.
# get_cycle_events is the key tool: reads the agent's thinking/reasoning.
# get_cycle_prompt shows the full context the agent had (positions, account,
# market state) so the observer can evaluate decisions in context.
LIGHT_DREAM_TOOLS: tuple[str, ...] = tuple(
    fn.__name__
    for fn in [
        get_session_metrics,
        get_cycle_events,
        get_cycle_history,
        get_cycle_prompt,
        get_notes,
        get_note,
        get_running_memory,
    ]
)


_QUERY_MAX_CHARS = 500_000


@tool_spec(LOCAL_READ, role=AgentRole.OPS_MONITOR)
async def query_database(
    sql: Annotated[str, Field(description="SQL query to execute against the tracking database")],
) -> str:
    """Execute a read-only SQL query against the tracking database.

    Returns results as formatted text with column headers and rows.
    The connection is opened in SQLite read-only mode — only SELECT, PRAGMA,
    EXPLAIN, and WITH statements succeed.  Output is capped at ~500K characters;
    use LIMIT/OFFSET in your SQL to paginate large result sets.
    """
    import sqlite3

    from printer.support.paths import DB_PATH

    def _run() -> str:
        conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
        # mode=ro covers the main DB; block ATTACH so a crafted query can't open
        # a writable second database and escape read-only.
        conn.setlimit(sqlite3.SQLITE_LIMIT_ATTACHED, 0)
        try:
            cursor = conn.execute(sql)
            if cursor.description is None:
                return "(no results)"
            columns = [desc[0] for desc in cursor.description]
            header = "\t".join(columns)
            # Accumulate incrementally, stopping once past the char budget —
            # a huge result set never materializes in memory. ``total`` mirrors
            # the joined length exactly (header + "\n" + line per row).
            lines = [header]
            total = len(header)
            for row in cursor:
                line = "\t".join(str(v) for v in row)
                lines.append(line)
                total += 1 + len(line)
                if total > _QUERY_MAX_CHARS:
                    break
            if len(lines) == 1:
                return "(no rows returned)"
            result = "\n".join(lines)
            if total > _QUERY_MAX_CHARS:
                result = result[:_QUERY_MAX_CHARS] + (
                    "\n\n[OUTPUT TRUNCATED — result exceeded 500K characters. "
                    "Use LIMIT/OFFSET in your SQL to paginate.]"
                )
            return result
        finally:
            conn.close()

    return await asyncio.to_thread(_run)


# get_trading_clock already serves stocks/options; surface get_current_time only
# to markets that have no clock tool of their own (crypto, prediction).
_CLOCKLESS_MARKETS = frozenset(MarketType) - {MarketType.STOCKS, MarketType.OPTIONS}


@tool_spec(LOCAL_READ, tags=CORE_TAG, market=_CLOCKLESS_MARKETS)
async def get_current_time() -> CurrentTime:
    """Get the current wall-clock time, fresh as of right now.

    The time in your prompt is captured when the cycle starts and goes stale
    as the cycle runs (research, sub-tasks, waiting on data). Call this when
    you need an accurate "now": to check how old a quote, news item, or post
    is; to measure how long until an event resolves or a market opens/closes;
    or to decide how long to wait before your next cycle.

    Returns three fields — utc (ISO 8601, e.g. "2026-05-27T14:30:05Z"),
    eastern (US Eastern, e.g. "2026-05-27 10:30 EDT"; auto-handles EDT/EST),
    and weekday (e.g. "Wednesday").
    """
    now = datetime.now(UTC)
    et = now.astimezone(ZoneInfo("America/New_York"))
    return CurrentTime(
        utc=now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        eastern=et.strftime("%Y-%m-%d %H:%M %Z"),
        weekday=et.strftime("%A"),
    )


COMMON_TOOLS: tuple[Callable[..., Any], ...] = (
    # Core tools (all sessions)
    save_note,
    get_notes,
    get_note,
    delete_note,
    get_session_metrics,
    get_trade_history,
    get_portfolio_history,
    get_cycle_history,
    search_history,
    get_orders,
    get_order,
    get_fill_history,
    cancel_order,
    cancel_all_orders,
    get_positions,
    get_portfolio,
    get_running_memory,
    get_current_time,
    send_feedback,
    # Dreamer-only introspection tools
    get_cycle_prompt,
    get_cycle_tool_calls,
    get_tool_call,
    get_cycle_events,
    get_round_trip_analysis,
    get_previous_reviews,
    # Ops monitor tools
    query_database,
)

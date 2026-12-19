"""Runs helpers — format agent_runs rows for the `/runs` list page."""

import json
from decimal import Decimal, InvalidOperation
from typing import Any

from printer.dashboard.formatters import (
    agent_type_label,
    fmt_decimal,
    fmt_duration_ms,
)
from printer.dashboard.routes._data import PageInfo
from printer.support.types import AGENT_ROLE_VALUES, AgentRole
from printer.tracking.models import AgentRunRow
from printer.tracking.store import TrackingStore


def format_result_pretty(raw_result: str | None) -> str | None:
    """Pretty-print a run's stored result_json; fall back to the raw string."""
    if not raw_result:
        return None
    try:
        return json.dumps(json.loads(raw_result), indent=2)
    except json.JSONDecodeError, TypeError:
        return raw_result


def _fmt_tokens(input_tokens: int | None, output_tokens: int | None) -> str:
    """Render input → output token counts in compact 'k' form."""
    if input_tokens is None and output_tokens is None:
        return "—"
    return f"{_fmt_k(input_tokens)} → {_fmt_k(output_tokens)}"


def _fmt_k(n: int | None) -> str:
    if n is None:
        return "—"
    if n < 1000:
        return str(n)
    if n < 1_000_000:
        return f"{round(n / 1000)}k"
    return f"{n / 1_000_000:.1f}M"


def fmt_run_cost(cost: str | None) -> str:
    """Render Decimal-string cost as ``$0.0432``; ``—`` if missing.

    Per-row uses 4 decimal places so cycles costing fractions of a cent don't
    flatten to ``$0.00``.
    """
    if not cost:
        return "—"
    try:
        return fmt_decimal(Decimal(cost), places=4)
    except InvalidOperation:
        return "—"


def format_session_cost_summary(totals: dict[str, Any]) -> dict[str, str]:
    """Render aggregate token / cost numbers from ``session_cost_totals``.

    ``runs_with_metrics`` distinguishes "no cost data yet" from "$0.00".
    ``billed`` is the billed API-key part, empty when there is none.
    """
    runs = int(totals.get("runs_with_metrics", 0))
    if not runs:
        return {"cost": "—", "tokens": "—", "runs_counted": "0", "billed": ""}
    billed = Decimal(str(totals["billed_cost_usd"]))
    return {
        "cost": fmt_decimal(Decimal(str(totals["cost_usd"]))),
        "billed": fmt_decimal(billed) if billed else "",
        "tokens": _fmt_tokens(
            int(totals.get("input_tokens", 0)),
            int(totals.get("output_tokens", 0)),
        ),
        "runs_counted": str(runs),
    }


def build_run_rows(runs: list[AgentRunRow], sessions: set[str]) -> list[dict[str, Any]]:
    """Format agent_runs rows for the `/runs` page table.

    Every row links to the generic ``/runs/{id}`` detail page — no per-type
    overrides, so new agent types need zero dashboard code to appear. A run's
    session id links only when it names one of *sessions*: the ops monitor's
    instance-wide runs carry a placeholder id.
    """
    rows: list[dict[str, Any]] = []
    for r in runs:
        session_id = r.get("session_id")
        if session_id not in sessions:
            session_id = None
        cycle_id = r.get("cycle_id")
        rows.append(
            {
                "id": r["id"],
                "agent_type": r["agent_type"],
                "type_label": agent_type_label(r["agent_type"]),
                "session_id": session_id or "",
                "session_short": (session_id or "")[:8],
                "cycle_id": cycle_id or "",
                "cycle_short": (cycle_id or "")[:8],
                "status": r["status"],
                "started_at": r.get("started_at") or "",
                "duration": fmt_duration_ms(r.get("duration_ms")),
                "tokens": _fmt_tokens(r.get("input_tokens"), r.get("output_tokens")),
                "cost": fmt_run_cost(r.get("cost_usd")),
                "billed": r["billed"],
                "detail_url": f"/runs/{r['id']}",
            }
        )
    return rows


async def build_runs_context(
    store: TrackingStore,
    *,
    page: int,
    per_page: int,
    agent_type: str,
    session_id: str,
) -> dict[str, Any]:
    """Shared context builder for `/runs` and `/partials/runs`."""
    if agent_type and agent_type in AGENT_ROLE_VALUES:
        agent_types: list[AgentRole] | None = [AgentRole(agent_type)]
        active_type = agent_type
    else:
        agent_types = None
        active_type = ""
    sid = session_id.strip() or None
    total = await store.count_agent_runs(agent_types=agent_types, session_id=sid)
    page_info = PageInfo.validated(page, per_page, total)
    runs = await store.list_agent_runs(
        limit=page_info.per_page,
        offset=page_info.offset,
        agent_types=agent_types,
        session_id=sid,
    )
    named = list({named_id for r in runs if (named_id := r.get("session_id"))})
    sessions = {s.id for s in await store.get_sessions_bulk(named)}
    return {
        "runs": build_run_rows(runs, sessions),
        "runs_page_info": page_info,
        "agent_type_filter": active_type,
        "session_filter": sid or "",
        "agent_type_options": [
            {"value": role.value, "label": agent_type_label(role.value).title()}
            for role in AgentRole
        ],
    }

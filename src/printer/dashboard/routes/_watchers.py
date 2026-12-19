"""Watcher-specific helpers for display and data fetching."""

import asyncio
from typing import Any

from printer.agents.sleep.numeric_triggers import OptimizedWatcher
from printer.dashboard.formatters import fmt_watcher_duration
from printer.dashboard.routes._formatting import watcher_check_result
from printer.mcp.tools.meta.advisor import AdvisorVerdict
from printer.support.types import AgentRole
from printer.tracking.models import WatcherCheckStatus, WatcherRowFull, WatcherStatus
from printer.tracking.store import TrackingStore


def parse_optimizer_plan(triggers_json: str) -> OptimizedWatcher:
    """Parse triggers_json into a plan; empty on missing or unparseable input."""
    if not triggers_json:
        return OptimizedWatcher()
    try:
        return OptimizedWatcher.model_validate_json(triggers_json)
    except ValueError:
        return OptimizedWatcher()


def watcher_duration(w: WatcherRowFull) -> str:
    """Compute human-readable duration for a watcher."""
    created = str(w["created_at"])
    if w["status"] == WatcherStatus.TRIGGERED and w.get("triggered_at"):
        return fmt_watcher_duration(created, str(w["triggered_at"]))
    if w["status"] == WatcherStatus.ACTIVE:
        return fmt_watcher_duration(created, None)
    if w["status"] == WatcherStatus.EXPIRED and w.get("expired_at"):
        return fmt_watcher_duration(created, str(w["expired_at"]))
    return "—"


async def prepare_cycle_watcher_data(store: TrackingStore, cycle_id: str) -> dict[str, Any]:
    """Fetch and prepare watcher template data for a single cycle."""
    watcher = await store.get_cycle_watcher(cycle_id)
    watcher_id = str(watcher["id"]) if watcher else None
    watcher_stats = await store.get_watcher_check_stats([watcher_id]) if watcher_id else {}
    duration = watcher_duration(watcher) if watcher else ""
    return {
        "watcher": watcher,
        "watcher_stats": watcher_stats,
        "watcher_duration": duration,
    }


async def prepare_session_watcher_data(
    store: TrackingStore,
    active: list[WatcherRowFull],
) -> dict[str, Any]:
    """Prepare watcher template data for the session page from its *active* watchers
    (newest first); expired and triggered ones are history and show nothing."""
    if not active:
        return {"latest_watcher": None}
    latest = active[0]
    latest_id = str(latest["id"])

    stats, check = await asyncio.gather(
        store.get_watcher_check_stats([latest_id]), store.get_latest_watcher_check(latest_id)
    )
    check_count = stats[latest_id]["check_count"] if latest_id in stats else 0
    error_count = stats[latest_id]["error_count"] if latest_id in stats else 0

    latest_check: dict[str, str] | None = None
    if check:
        # Styled as a failure rather than passed off as the watcher's market
        # observation. Outcome from the persisted status, message from ``error``.
        failed = check["status"] == WatcherCheckStatus.ERROR
        latest_check = {
            "summary": check["summary"],
            "error": (check["error"] or "") if failed else "",
            "status": check["status"],
            "result_text": watcher_check_result(check["status"]),
        }

    return {
        "latest_watcher": latest,
        "latest_watcher_duration": watcher_duration(latest),
        "latest_watcher_check_count": check_count,
        "latest_watcher_error_count": error_count,
        "latest_check": latest_check,
    }


async def prepare_advisor_run(store: TrackingStore, check_id: str) -> dict[str, Any] | None:
    """Latest advisor verdict for a watcher check, parsed for template display.

    Returns ``None`` when no advisor consulted on this check. Otherwise the
    dict carries ``id`` (link target), ``agree``, ``reason``, and
    ``suggested_action`` parsed from the advisor's ``result_json``. ``agree``
    is ``None`` when the row exists but the verdict couldn't be parsed
    (interrupted/old/garbled write) — the template still shows the link.
    """
    row = await store.get_latest_child_run(check_id, AgentRole.ADVISOR)
    if row is None:
        return None
    unparsed = {"id": row["id"], "agree": None, "reason": "", "suggested_action": ""}
    raw = row.get("result_json")
    if not raw:
        return unparsed
    try:
        verdict = AdvisorVerdict.model_validate_json(raw)
    except ValueError:
        return unparsed
    return {
        "id": row["id"],
        "agree": verdict.agree,
        "reason": verdict.reason,
        "suggested_action": verdict.suggested_action,
    }

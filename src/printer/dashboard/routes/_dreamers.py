"""Dreamer-specific helpers for display and data fetching."""

from typing import Any

from printer.agents.sleep.dreamer import parse_learnings_json
from printer.dashboard.formatters import fmt_duration_ms
from printer.tracking.models import AgentRunStatus, DreamRow


def prepare_session_dream_data(
    latest_dream: DreamRow | None, latest_cycle_id: str = ""
) -> dict[str, Any]:
    """Prepare dream template data for the session page.

    Only surfaces the dream card when it's currently running or was triggered
    by the latest cycle.  Stale dreams belong in the Dreams tab history.
    """
    if latest_dream is not None:
        is_running = latest_dream["status"] == AgentRunStatus.RUNNING
        matches_cycle = latest_dream["cycle_id"] == latest_cycle_id
        if not (is_running or matches_cycle):
            latest_dream = None
    return {
        "latest_dream": latest_dream,
        "latest_dream_duration": fmt_duration_ms(latest_dream.get("duration_ms"))
        if latest_dream
        else None,
        "latest_dream_learnings": parse_learnings(latest_dream) if latest_dream else None,
    }


def parse_learnings(dream: DreamRow) -> list[dict[str, str]]:
    """Parse learnings_json into a list of dicts."""
    return [lr.model_dump() for lr in parse_learnings_json(dream.get("learnings_json"))]


def dream_header_context(dream: DreamRow, after_cycle: int | None) -> dict[str, Any]:
    """Every template variable the dream header renders.

    The header is rendered both inside the full page and on its own for live
    refresh, so a field either one supplied alone would be missing from the other.
    """
    return {
        "dream": dream,
        "dream_after_cycle": after_cycle,
        "dream_duration": fmt_duration_ms(dream.get("duration_ms")),
        "dream_learnings": parse_learnings(dream),
    }


def build_dream_rows(
    dreams: list[DreamRow],
    total: int,
    cycle_numbers: dict[str, int],
    offset: int = 0,
) -> list[dict[str, Any]]:
    """Format dream rows for table display.

    ``cycle_numbers`` maps cycle id to cycle number for the dreams' cycles.
    """
    rows: list[dict[str, Any]] = []
    for i, d in enumerate(dreams):
        learnings = parse_learnings(d)
        rows.append(
            {
                "id": d["id"],
                "number": total - offset - i,
                "status": d["status"],
                "started_at": d["started_at"],
                "duration": fmt_duration_ms(d.get("duration_ms")),
                "learnings_count": len(learnings),
                "after_cycle": cycle_numbers.get(d["cycle_id"]),
                "assessment": (d.get("assessment") or "")[:100],
                "assessment_truncated": len(d.get("assessment") or "") > 100,
                "delivered": d.get("delivered_at") is not None,
            }
        )
    return rows

"""Formatting helpers for dashboard templates, returning plain strings and dicts."""

import difflib
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal

from printer.support.utils import ensure_utc, format_duration
from printer.tracking.models import OrderLog


def agent_type_label(agent_type: str) -> str:
    """Human-readable label for an agent_type/role value (``ops_monitor`` → ``ops monitor``)."""
    return agent_type.replace("_", " ")


_CENT = Decimal("0.01")


def cents(d: Decimal) -> Decimal:
    """*d* to the cent, rounded as ``fmt_decimal`` and ``fmt_pnl`` show it, so a total
    of rounded rows equals the rows a person adds up."""
    return d.quantize(_CENT)


def fmt_decimal(d: Decimal, prefix: str = "$", places: int = 2) -> str:
    """Format a Decimal as a currency string."""
    if d < 0:
        return f"-{prefix}{abs(d):,.{places}f}"
    return f"{prefix}{d:,.{places}f}"


def fmt_pnl(d: Decimal | None) -> dict[str, str]:
    """Format a P&L value with +/- sign and CSS class; a value that displays as $0 is
    neutral, and None reads as unknown."""
    if d is None:
        return {"value": "—", "css_class": "dim"}
    shown = cents(d)  # the displayed precision, so the color matches the figure
    if shown == 0:
        return {"value": "$0.00", "css_class": "dim"}
    sign = "+" if shown > 0 else "-"
    return {
        "value": f"{sign}${abs(shown):,.2f}",
        "css_class": "positive" if shown > 0 else "negative",
    }


def fmt_pnl_compact(d: Decimal) -> str:
    """Compact P&L for space-constrained cells: "+$1.2k", "-$450", "+$4.5"."""
    cents = d.quantize(Decimal("0.01"))
    if cents == 0:
        return "$0"
    sign = "+" if cents > 0 else "-"
    mag = abs(cents)
    if mag >= 10000:
        return f"{sign}${mag / 1000:,.0f}k"
    if mag >= 1000:
        return f"{sign}${mag / 1000:.1f}k"
    if mag >= 10:
        return f"{sign}${mag:.0f}"
    return f"{sign}${mag:.1f}"


def fmt_pnl_pct(d: Decimal | None) -> dict[str, str]:
    """Format a P&L percentage with CSS class; a value that displays as 0% is neutral,
    and None reads as unknown."""
    if d is None:
        return {"value": "—", "css_class": "dim"}
    if (d * 100).quantize(Decimal("0.01")) == 0:  # round to the displayed precision
        return {"value": "0.00%", "css_class": "dim"}
    return {"value": f"{d:+.2%}", "css_class": "positive" if d > 0 else "negative"}


def fmt_pct(d: Decimal) -> str:
    """Format a Decimal ratio as a percentage string (e.g. 0.05 → '5.00%')."""
    return f"{d:.2%}"


def fmt_duration(started_at: datetime, ended_at: datetime | None, *, compact: bool = False) -> str:
    """Format a time duration as a human-readable string.

    With *compact*, only the leading unit is shown ("1h 15m" → "1h") for
    space-constrained table columns.
    """
    end = ended_at or datetime.now(UTC)
    seconds = int((end - started_at).total_seconds())
    return format_duration(seconds, compact=compact)


# One color per status word, wherever it renders: red only when something broke,
# amber when it can't run as it should, plain for a normal finish, dim for an
# expected ending or a quiet state. A word missing here raises, so a new status
# gets its color on purpose.
_STATUS_CLASSES: dict[str, str] = {
    # live
    "running": "status-running",
    "active": "status-running",  # a watcher on guard
    "sleeping": "status-sleeping",
    # can't run as it should
    "stopping": "status-stopping",
    "degraded": "status-degraded",
    "rate_limited": "warning",
    "suspended": "warning",
    # a normal finish
    "completed": "",
    "filled": "",
    "partially_filled": "",
    "executed": "",  # Kalshi's filled
    # it fired, or went ahead
    "triggered": "positive",
    "approved": "positive",
    "resolved": "positive",  # an operator outcome
    # something broke
    "failed": "negative",
    "error": "negative",
    "rejected": "negative",
    # an expected ending
    "stopped": "status-stopped",
    "canceled": "dim",
    "cancelled": "dim",
    "expired": "dim",
    "replaced": "dim",
    "done_for_day": "dim",
    "skipped": "dim",
    "denied": "dim",
    "dismissed": "dim",
    # quiet: a check that didn't fire, a tool call that went as expected
    "ok": "dim",
    "refused": "dim",
    "benign": "dim",
    # an order still open
    "submitted": "dim",
    "new": "dim",
    "accepted": "dim",
    "accepted_for_bidding": "dim",
    "pending_new": "dim",
    "pending_cancel": "dim",
    "pending_replace": "dim",
    "held": "dim",
    "resting": "dim",
    "calculated": "dim",
}


def status_class(status: str) -> str:
    """CSS class for any status word: session, cycle, run, watcher, check, order, tool call."""
    css_class = _STATUS_CLASSES.get(status.lower())
    if css_class is None:
        raise ValueError(f"No color for status {status!r}")
    return css_class


def fmt_watcher_duration(created_at_iso: str, ended_at_iso: str | None) -> str:
    """Format a watcher's active duration from ISO timestamp strings."""
    started = ensure_utc(created_at_iso)
    ended = ensure_utc(ended_at_iso) if ended_at_iso else None
    return fmt_duration(started, ended)


def fmt_duration_ms(ms: int | None) -> str:
    """Format a duration from milliseconds to a human-readable string."""
    if ms is None:
        return "—"
    return format_duration(int(ms / 1000))


def group_orders_by_cycle(orders: list[OrderLog]) -> dict[str, list[OrderLog]]:
    """Group orders by cycle_id for efficient per-cycle metric computation."""
    grouped: dict[str, list[OrderLog]] = defaultdict(list)
    for o in orders:
        grouped[o.cycle_id].append(o)
    return grouped


@dataclass(frozen=True)
class DiffLine:
    """A single line of a rendered diff, tagged for display styling."""

    tag: str  # "add" | "del" | "ctx" | "gap"
    text: str


def memory_diff_lines(old: str, new: str) -> list[DiffLine]:
    """Unified diff between two memory snapshots, as tagged lines for display."""
    out: list[DiffLine] = []
    # unified_diff emits the `---`/`+++` file headers exactly once before the first
    # hunk (or nothing when identical). Drop them positionally — matching on the
    # `---`/`+++` prefix would also swallow content lines like a markdown `---` rule.
    diff = list(difflib.unified_diff(old.splitlines(), new.splitlines(), lineterm="", n=3))
    for line in diff[2:]:
        if line.startswith("@@"):
            out.append(DiffLine("gap", "⋯"))
        elif line.startswith("+"):
            out.append(DiffLine("add", line))
        elif line.startswith("-"):
            out.append(DiffLine("del", line))
        else:
            out.append(DiffLine("ctx", line))
    return out

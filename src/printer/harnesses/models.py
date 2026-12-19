"""Structured output models for agent harnesses."""

from datetime import UTC, datetime
from decimal import Decimal
from typing import TYPE_CHECKING

import structlog
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from printer.agents.sleep.watcher_spec import WatcherSpec
from printer.support.utils import ensure_utc as _ensure_utc
from printer.support.utils import format_duration

if TYPE_CHECKING:
    from printer.tracking.store import TrackingStore

logger = structlog.get_logger()


def _fmt_tokens(n: int) -> str:
    """Format a token count as human-readable (e.g. 142000 → '142k')."""
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 1_000:
        return f"{n / 1_000:.0f}k"
    return str(n)


def format_run_summary(
    *,
    duration_ms: int | None = None,
    input_tokens: int = 0,
    output_tokens: int = 0,
    cache_read_input_tokens: int = 0,
    cost_usd: Decimal | None = None,
    num_turns: int | None = None,
    peak_context_tokens: int = 0,
    compactions: int = 0,
    compaction_attempts: int = 0,
) -> str:
    """Build a run summary body string (tag-free, for cycle_events storage)."""
    parts: list[str] = []
    if duration_ms is not None:
        parts.append(f"duration: {format_duration(duration_ms // 1000)}")
    if input_tokens or output_tokens:
        tok = f"tokens: {_fmt_tokens(input_tokens)} in"
        if cache_read_input_tokens:
            tok += f" ({_fmt_tokens(cache_read_input_tokens)} cached)"
        tok += f" / {_fmt_tokens(output_tokens)} out"
        parts.append(tok)
    if cost_usd:
        parts.append(f"cost: ${cost_usd:.2f}")
    if num_turns is not None:
        parts.append(f"turns: {num_turns}")
    if peak_context_tokens:
        parts.append(f"peak context: {_fmt_tokens(peak_context_tokens)}")
    if compactions:
        parts.append(f"compactions: {compactions}")
    if compaction_attempts > compactions:
        parts.append(f"failed compaction attempts: {compaction_attempts - compactions}")
    return " | ".join(parts)


# Harness-native web search as each harness names it in the event log.
CLAUDE_WEB_SEARCH_TOOL = "WebSearch"
OPENAI_WEB_SEARCH_TOOL = "web_search"


# The main agent's structured output. The docstring and field descriptions ship
# in its report schema on every cycle.
class CycleReport(BaseModel):
    """Your report for this cycle, and when to wake next."""

    model_config = ConfigDict(extra="forbid")

    summary: str = Field(
        default="",
        description="Context for your next cycle. Include what you did, what you observed, "
        "and anything carried forward from previous cycles that's still relevant. "
        "Your next cycle sees this, your notes, and live state.",
    )
    next_cycle_plan: str = Field(
        default="",
        description="Where you expect to pick up next cycle — the symbols, levels, and "
        "events you're watching and what would change your read. A starting point your "
        "next wake re-grounds against, not a fixed commitment.",
    )
    wait_seconds: float | None = Field(
        default=None,
        gt=0,
        le=86400,
        description="Seconds until next cycle. Match it to how fast what you're waiting on "
        "can change, and lean longer when a watcher is covering the gap. "
        "If omitted, falls through to strategy default.",
    )
    wake_at: str = Field(
        default="",
        description="Absolute UTC time to wake for the next cycle. Use instead of "
        "wait_seconds when targeting a specific event like market open/close; "
        "ordinary spacing belongs in wait_seconds. "
        "ISO 8601 format, e.g. '2026-02-24T14:30:00Z'. "
        "When set, overrides wait_seconds. Empty string means not set.",
    )
    watcher: WatcherSpec | None = Field(
        default=None,
        description="Set to wake early during sleep when a condition becomes "
        "true — price/level triggers, news events, macro/geopolitical "
        "developments, or anything else you'd check by hand. A lightweight "
        "agent with tool access (quotes, news, web search) checks every "
        "poll_seconds.",
    )

    @field_validator("wake_at", mode="before")
    @classmethod
    def _coerce_wake_at(cls, v: str | datetime | None) -> str:
        if v is None or v == "":
            return ""
        if isinstance(v, datetime):
            # Agent output boundary — assume UTC for naive datetimes
            if v.tzinfo is None:
                v = v.replace(tzinfo=UTC)
            return _ensure_utc(v).isoformat()
        # String — validate it parses, normalize to UTC
        parsed = datetime.fromisoformat(str(v))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        return _ensure_utc(parsed).isoformat()

    def wake_at_dt(self) -> datetime | None:
        """Parse wake_at string into a datetime, or None if empty."""
        if not self.wake_at:
            return None
        return _ensure_utc(self.wake_at)


async def load_last_report(store: TrackingStore, session_id: str) -> CycleReport | None:
    """The session's newest report, or None when it has none or the stored one
    no longer fits today's schema."""
    cycle = await store.get_last_report_cycle(session_id)
    if cycle is None or cycle.structured_output is None:
        return None
    try:
        return CycleReport.model_validate_json(cycle.structured_output)
    except ValidationError:
        logger.warning(
            "failed_to_parse_previous_report",
            session_id=session_id,
            structured_json_length=len(cycle.structured_output),
        )
        return None

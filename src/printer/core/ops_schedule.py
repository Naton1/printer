"""When the next ops review fires — shared by the manager loop and the dashboard."""

from dataclasses import dataclass
from datetime import UTC, datetime

from printer.support.backoff import exponential_backoff
from printer.support.utils import ensure_utc
from printer.tracking.models import AgentRunStatus

OPS_RETRY_BACKOFF = 3600.0  # 1 hour
# An overdue schedule must never fire the moment the process boots.
OPS_MIN_WAIT = 900.0  # 15 minutes


@dataclass(frozen=True)
class OpsSchedule:
    """The next ops review's timing, plus the attempt history behind it."""

    wait_seconds: float
    last_attempt: str | None
    last_status: AgentRunStatus | None
    consecutive_failures: int


def ops_schedule(attempts: list[tuple[str, AgentRunStatus]], interval: float) -> OpsSchedule:
    """Schedule the next review from recent ``(started_at, status)`` runs, newest first.

    Anchored on the last *attempt* rather than the last success, so a review
    that stops completing can't leave the clock permanently overdue and fire a
    fresh (expensive) run on every process start.  A run that didn't complete
    retries sooner than the full interval — an aborted review is exactly when
    ops coverage matters — but each further failure doubles the retry so a
    persistent outage doesn't burn a review an hour.
    """
    if not attempts:
        return OpsSchedule(interval, None, None, 0)
    started_at, status = attempts[0]
    # Attempts since the last completed one — the run list is newest-first.  A review
    # still in flight is neither, and counting it would flag a healthy system as
    # degraded for the whole time it works.
    settled = [s for _, s in attempts if s != AgentRunStatus.RUNNING]
    failures = next(
        (i for i, s in enumerate(settled) if s == AgentRunStatus.COMPLETED),
        len(settled),
    )
    due = interval
    if failures:
        due = exponential_backoff(failures, base_seconds=OPS_RETRY_BACKOFF, max_seconds=interval)
    elapsed = (datetime.now(UTC) - ensure_utc(started_at)).total_seconds()
    floor = min(OPS_MIN_WAIT, interval)
    return OpsSchedule(max(floor, due - elapsed), started_at, status, failures)

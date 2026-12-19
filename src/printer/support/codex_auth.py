"""When a codex CLI auth.json was last refreshed, and whether that time can be trusted."""

from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from typing import Any

# How far a last_refresh may run ahead of this host's clock, for skew between machines.
# Past it the time can't come from a refresh: kept, it would outrank every real one.
LAST_REFRESH_SKEW = timedelta(minutes=5)


def last_refresh(auth: Mapping[str, Any]) -> datetime | None:
    """The auth.json's ``last_refresh``, in UTC; None when it has none, or one that
    doesn't parse."""
    value = auth.get("last_refresh")
    if not isinstance(value, str):
        return None
    try:
        at = datetime.fromisoformat(value)
    except ValueError:
        return None
    return at.replace(tzinfo=UTC) if at.tzinfo is None else at.astimezone(UTC)


def refreshed_in_the_future(at: datetime) -> bool:
    """Whether *at* is later than now by more than ``LAST_REFRESH_SKEW``."""
    return at > datetime.now(UTC) + LAST_REFRESH_SKEW

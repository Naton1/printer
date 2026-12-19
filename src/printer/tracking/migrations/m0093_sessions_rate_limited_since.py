"""sessions.rate_limited_since — when the session's current rate-limit streak began.

The rate-limit auto-stop waits out a streak longer than any usage window, so the
start has to outlive a restart. NULL while the session isn't rate-limited.
"""

from printer.tracking.migrations import Migration

migration = Migration(
    version=93,
    description="sessions.rate_limited_since",
    sql="ALTER TABLE sessions ADD COLUMN rate_limited_since TEXT;\n",
)

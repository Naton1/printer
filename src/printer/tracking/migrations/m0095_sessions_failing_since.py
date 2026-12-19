"""sessions.failing_since — when the session's current failure streak began.

The failure stop waits out a provider outage by time, so the start has to
outlive a restart. NULL while the session isn't failing.
"""

from printer.tracking.migrations import Migration

migration = Migration(
    version=95,
    description="sessions.failing_since",
    sql="ALTER TABLE sessions ADD COLUMN failing_since TEXT;\n",
)

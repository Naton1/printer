"""sessions.failing_reason — the latest failure of the session's current failure
streak, as one bounded line, so a failing or automatically stopped session can say
why. NULL while it isn't failing, and on rows from before this migration.
"""

from printer.tracking.migrations import Migration

migration = Migration(
    version=106,
    description="sessions.failing_reason",
    sql="ALTER TABLE sessions ADD COLUMN failing_reason TEXT;\n",
)

"""Add restart_requested flag to sessions table."""

from printer.tracking.migrations import Migration

migration = Migration(
    version=15,
    description="Add restart_requested flag for surviving SIGKILL during shutdown",
    sql="""\
ALTER TABLE sessions ADD COLUMN restart_requested BOOLEAN DEFAULT 0;
""",
)

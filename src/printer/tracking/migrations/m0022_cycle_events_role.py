"""Add role column to cycle_events for agent/watcher/dreamer distinction."""

from printer.tracking.migrations import Migration

migration = Migration(
    version=22,
    description="Add role column to cycle_events",
    sql="""\
ALTER TABLE cycle_events ADD COLUMN role TEXT NOT NULL DEFAULT 'agent';
""",
)

"""Add role column to tool_calls table."""

from printer.tracking.migrations import Migration

migration = Migration(
    version=3,
    description="Add role column to tool_calls",
    sql="""\
ALTER TABLE tool_calls ADD COLUMN role TEXT NOT NULL DEFAULT 'agent';
""",
)

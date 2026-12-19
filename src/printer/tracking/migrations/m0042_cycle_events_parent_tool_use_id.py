"""Add parent_tool_use_id to cycle_events for subagent attribution."""

from printer.tracking.migrations import Migration

migration = Migration(
    version=42,
    description="Add parent_tool_use_id to cycle_events for subagent attribution",
    sql="ALTER TABLE cycle_events ADD COLUMN parent_tool_use_id TEXT;",
)

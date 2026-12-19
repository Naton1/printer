"""Add subagent_name to tool_calls for subagent attribution."""

from printer.tracking.migrations import Migration

migration = Migration(
    version=43,
    description="Add subagent_name to tool_calls for subagent attribution",
    sql="""
        ALTER TABLE tool_calls ADD COLUMN subagent_name TEXT DEFAULT '';
        CREATE INDEX IF NOT EXISTS idx_tool_calls_subagent_name
            ON tool_calls(cycle_id, subagent_name);
    """,
)

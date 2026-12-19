"""Add indexes for cross-session tool call queries."""

from printer.tracking.migrations import Migration

migration = Migration(
    version=41,
    description="Add indexes for cross-session tool call queries",
    sql="""\
CREATE INDEX IF NOT EXISTS idx_tool_calls_tool_name ON tool_calls(tool_name);
CREATE INDEX IF NOT EXISTS idx_tool_calls_timestamp ON tool_calls(timestamp DESC);
""",
)

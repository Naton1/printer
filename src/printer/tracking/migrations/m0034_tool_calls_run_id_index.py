"""Add index on tool_calls.run_id for sub-agent scoped queries."""

from printer.tracking.migrations import Migration

migration = Migration(
    version=34,
    description="Index tool_calls.run_id for sub-agent scoped queries",
    sql="""\
CREATE INDEX IF NOT EXISTS idx_tool_calls_run_id ON tool_calls(run_id);
""",
)

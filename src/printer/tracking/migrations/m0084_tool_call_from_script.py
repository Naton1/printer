"""Mark tool calls a workspace script made under its agent's bearer.

Workspace scripts (``mcp_tools.py``) call tools with the agent's own token, so a
script's fan-out was indistinguishable from the agent's own research in the
audit without diffing cycle_events against tool_calls. The script client now
tags its requests; forward rows record it. No backfill: past rows carry no
signal.
"""

from printer.tracking.migrations import Migration

migration = Migration(
    version=84,
    description="Add tool_calls.from_script",
    sql="ALTER TABLE tool_calls ADD COLUMN from_script INTEGER NOT NULL DEFAULT 0;\n",
)

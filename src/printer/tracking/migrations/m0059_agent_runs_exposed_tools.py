"""Persist the MCP tool list exposed to each agent run.

Captured at run-context registration time and stored as a JSON array of tool
names. Nullable: NULL means "not captured" (pre-existing rows or paths
that don't register a run context), empty array means "no tools exposed".
This gives the dashboard a per-run audit surface for tool-leak detection.
"""

from printer.tracking.migrations import Migration

migration = Migration(
    version=59,
    description="Add agent_runs.exposed_tools for per-run MCP tool audit",
    sql="ALTER TABLE agent_runs ADD COLUMN exposed_tools TEXT;\n",
)

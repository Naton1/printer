"""Add result_json column to agent_runs.

Generic structured-output slot so any agent type can surface its result on
``/runs/{id}`` without needing a dedicated detail page.  The generic detail
handler reads ``result_json`` directly from ``agent_runs`` — domain-specific
pages continue to use their own columns (structured_output, assessment, etc.),
so the per-type ``*_full`` views created in m0046 don't need rebuilding here.
"""

from printer.tracking.migrations import Migration

migration = Migration(
    version=47,
    description="Add agent_runs.result_json for generic structured output",
    sql="ALTER TABLE agent_runs ADD COLUMN result_json TEXT;\n",
)

"""Add an error column to agent_runs.

Roles without a domain table (light dreamer, optimizer, advisor) had no
durable record of why a run failed — the cause was logged and dropped, and
log retention is shorter than the DB window the ops monitor and reviews read.
"""

from printer.tracking.migrations import Migration

migration = Migration(
    version=77,
    description="Add agent_runs.error for roles without a domain table",
    sql="ALTER TABLE agent_runs ADD COLUMN error TEXT;",
)

"""Rename sessions.backend → harness, cycles.backend → harness.

Recreates cycles_full view since SQLite's RENAME COLUMN doesn't propagate
into view definitions.
"""

from printer.tracking.migrations import Migration

migration = Migration(
    version=53,
    description="Rename backend column to harness on sessions and cycles",
    sql="""
DROP VIEW IF EXISTS cycles_full;
ALTER TABLE sessions RENAME COLUMN backend TO harness;
ALTER TABLE cycles   RENAME COLUMN backend TO harness;
CREATE VIEW cycles_full AS
SELECT c.id, c.harness, c.model, c.agent_role, c.strategy_name,
       c.config_snapshot, c.next_wake_at, c.structured_output,
       ar.session_id, ar.started_at, ar.ended_at, ar.status, ar.prompt
FROM cycles c JOIN agent_runs ar ON c.id = ar.id;
""",
)

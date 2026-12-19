"""Recreate ops_runs_full as a LEFT JOIN so in-progress runs (no ops_runs row yet) appear."""

from printer.tracking.migrations import Migration

migration = Migration(
    version=58,
    description="Recreate ops_runs_full as LEFT JOIN from agent_runs to include in-progress runs",
    sql="""\
DROP VIEW IF EXISTS ops_runs_full;
CREATE VIEW ops_runs_full AS
SELECT ar.id, o.assessment, o.error,
       ar.status, ar.started_at, ar.ended_at, ar.duration_ms,
       ar.prompt, ar.created_at
FROM agent_runs ar LEFT JOIN ops_runs o ON o.id = ar.id
WHERE ar.agent_type = 'ops_monitor';
""",
)

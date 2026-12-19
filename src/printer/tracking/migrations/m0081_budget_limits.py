"""Persist the budget limits beside the counts.

budget_calls/budget_chars are numerators; the limits in force vary per
strategy and per deploy, so without the denominators on the row the counts
stop being interpretable the moment a limit is tuned.
"""

from printer.tracking.migrations import Migration

migration = Migration(
    version=81,
    description="agent_runs budget limit columns; dreams_full exposes them",
    sql="""\
ALTER TABLE agent_runs ADD COLUMN budget_call_limit INTEGER;
ALTER TABLE agent_runs ADD COLUMN budget_char_limit INTEGER;
DROP VIEW IF EXISTS dreams_full;
CREATE VIEW dreams_full AS
SELECT d.id, d.assessment, d.learnings_json, d.error,
       d.delivered_at, d.delivered_cycle_id, d.reason,
       ar.session_id, ar.cycle_id, ar.status, ar.started_at, ar.ended_at,
       ar.duration_ms, ar.prompt,
       ar.budget_calls, ar.budget_chars, ar.budget_call_limit,
       ar.budget_char_limit, ar.budget_refusals, ar.budget_exhausted
FROM dreams d JOIN agent_runs ar ON d.id = ar.id;
""",
)

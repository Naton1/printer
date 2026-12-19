"""Persist the run tree's final tool-budget ledger on agent_runs.

Deep dreams that exhausted their budget mid-review recorded
status='completed', error=NULL — the dropped validation work was visible only
as prose in the assessment (59 of 98 dreamer runs over 30 days hit budget
refusals with no trendable trace; refused=1 rows are excluded from error
aggregates by design, and audit truncation hides the char burn). The ledger
now lands on the owning run's row at completion; dreams_full exposes it so
degradation is queryable without FTS-searching prose. NULL = no budget was
enforced (or the row predates this migration).
"""

from printer.tracking.migrations import Migration

migration = Migration(
    version=80,
    description="agent_runs budget columns; dreams_full exposes them",
    sql="""\
ALTER TABLE agent_runs ADD COLUMN budget_calls INTEGER;
ALTER TABLE agent_runs ADD COLUMN budget_chars INTEGER;
ALTER TABLE agent_runs ADD COLUMN budget_refusals INTEGER;
ALTER TABLE agent_runs ADD COLUMN budget_exhausted INTEGER;
DROP VIEW dreams_full;
CREATE VIEW dreams_full AS
SELECT d.id, d.assessment, d.learnings_json, d.error,
       d.delivered_at, d.delivered_cycle_id, d.reason,
       ar.session_id, ar.cycle_id, ar.status, ar.started_at, ar.ended_at,
       ar.duration_ms, ar.prompt,
       ar.budget_calls, ar.budget_chars, ar.budget_refusals, ar.budget_exhausted
FROM dreams d JOIN agent_runs ar ON d.id = ar.id;
""",
)

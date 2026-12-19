"""Persist the delegate ceilings beside the run limits.

budget_exhausted means the delegate ceiling was reached (subagents stop at
subagent_call_share of each limit), so a row carrying only the run limit reads
as exhausted short of its limit. Existing rows all ran at the 0.75 share.
"""

from printer.tracking.migrations import Migration

migration = Migration(
    version=83,
    description="agent_runs budget delegate-ceiling columns; dreams_full exposes them",
    sql="""\
ALTER TABLE agent_runs ADD COLUMN budget_delegate_call_limit INTEGER;
ALTER TABLE agent_runs ADD COLUMN budget_delegate_char_limit INTEGER;
UPDATE agent_runs
SET budget_delegate_call_limit = MAX(1, CAST(budget_call_limit * 0.75 AS INTEGER)),
    budget_delegate_char_limit = MAX(1, CAST(budget_char_limit * 0.75 AS INTEGER))
WHERE budget_call_limit IS NOT NULL OR budget_char_limit IS NOT NULL;
DROP VIEW IF EXISTS dreams_full;
CREATE VIEW dreams_full AS
SELECT d.id, d.assessment, d.learnings_json, d.error,
       d.delivered_at, d.delivered_cycle_id, d.reason,
       ar.session_id, ar.cycle_id, ar.status, ar.started_at, ar.ended_at,
       ar.duration_ms, ar.prompt,
       ar.budget_calls, ar.budget_chars, ar.budget_call_limit,
       ar.budget_char_limit, ar.budget_delegate_call_limit,
       ar.budget_delegate_char_limit, ar.budget_refusals, ar.budget_exhausted
FROM dreams d JOIN agent_runs ar ON d.id = ar.id;
""",
)

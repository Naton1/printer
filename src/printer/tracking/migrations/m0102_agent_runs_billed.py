"""agent_runs.billed — the run's cost is billed API-key spend.

Cost is otherwise a list-price estimate of subscription use. Whether a run billed
an API key is decided when it runs and can change between restarts, so it is
recorded per run. NULL on every earlier row and every subscription run.

The partial index keeps the session header's billed sum index-only instead of
probing every run of the session; it stays empty without a key.
"""

from printer.tracking.migrations import Migration

migration = Migration(
    version=102,
    description="agent_runs.billed, with a billed-only session cost index",
    sql="""\
ALTER TABLE agent_runs ADD COLUMN billed INTEGER;
CREATE INDEX IF NOT EXISTS idx_agent_runs_billed_session
ON agent_runs(session_id, cost_usd) WHERE billed = 1;
""",
)

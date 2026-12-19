"""Persist token / cost metrics on agent_runs.

Every harness already produces these via ``AgentResult.metadata``; we use
``peak_context_tokens`` for one alert and discard the rest. Adding nullable
columns lets us query cost / context per run after the fact without forcing
any consumer up-front.

All columns are nullable — scripted runs and any harness path that doesn't
populate metadata stay NULL. Forcing zeros would corrupt aggregates.
"""

from printer.tracking.migrations import Migration

migration = Migration(
    version=54,
    description="Add token / cost metric columns to agent_runs",
    sql="""\
ALTER TABLE agent_runs ADD COLUMN input_tokens INTEGER;
ALTER TABLE agent_runs ADD COLUMN output_tokens INTEGER;
ALTER TABLE agent_runs ADD COLUMN cache_read_input_tokens INTEGER;
ALTER TABLE agent_runs ADD COLUMN cache_creation_input_tokens INTEGER;
ALTER TABLE agent_runs ADD COLUMN peak_context_tokens INTEGER;
ALTER TABLE agent_runs ADD COLUMN cost_usd TEXT;
""",
)

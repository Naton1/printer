"""Persist optimizer output on watchers.

Phase 3 adds an optimizer pass that extracts structured numeric triggers from
the agent's freeform watcher prompt at watcher-creation time. Triggers are
evaluated cheaply in a Python "Tier 1" fast path during sleep (30-60s
cadence) alongside the existing LLM "Tier 2" check.

Columns:
  triggers_json     — OptimizedWatcher (price + order-fill triggers) as JSON
  optimizer_run_id  — FK to agent_runs for the optimizer's LLM call
                      (gives cost/tokens/prompt/result via existing tracking)
"""

from printer.tracking.migrations import Migration

migration = Migration(
    version=56,
    description="Add triggers_json + optimizer_run_id to watchers",
    sql="""\
ALTER TABLE watchers ADD COLUMN triggers_json TEXT NOT NULL DEFAULT '[]';
ALTER TABLE watchers ADD COLUMN optimizer_run_id TEXT;
""",
)

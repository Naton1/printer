"""Read-path indexes for the dashboard's heaviest queries.

- ``agent_runs(started_at DESC, created_at DESC)`` lets the newest-first runs
  listing be fully index-served (the query drops its index-defeating COALESCE
  in the same change).
- ``idx_agent_runs_session_costs`` covers the per-session token/cost sums.
  The cost columns are stored after the large ``prompt``/``result_json`` text,
  so reading them from the table walks every row's overflow pages; the
  covering index turns thousands of scattered row probes into one narrow
  index-range scan.
- ``idx_tool_calls_tool_stats`` / ``idx_tool_calls_subagent_stats`` cover the
  usage aggregations so their scans never touch the wide
  ``args_json``/``result_text`` rows. The tool index leads with ``tool_name``
  because the planner prefers grouping in index order; giving it a covering
  index in that same order makes its favorite plan also the cheap one.
"""

from printer.tracking.migrations import Migration

migration = Migration(
    version=67,
    description="Covering/sort indexes for runs listing, session costs, tool stats",
    sql="""\
CREATE INDEX IF NOT EXISTS idx_agent_runs_started_created
ON agent_runs(started_at DESC, created_at DESC);
DROP INDEX IF EXISTS idx_agent_runs_started;
CREATE INDEX IF NOT EXISTS idx_agent_runs_session_costs
ON agent_runs(session_id, cost_usd, input_tokens, output_tokens,
              cache_read_input_tokens, cache_creation_input_tokens);
CREATE INDEX IF NOT EXISTS idx_tool_calls_tool_stats
ON tool_calls(tool_name, timestamp, duration_ms, error);
CREATE INDEX IF NOT EXISTS idx_tool_calls_subagent_stats
ON tool_calls(timestamp, subagent_name, role, cycle_id, error);
""",
)

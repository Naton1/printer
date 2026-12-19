"""Drop the FK on tool_calls.cycle_id to cycles.id.

The FK predates the m0046 agent_runs refactor — run_id is now the canonical
run link, and cycle_id is null/loose for non-cycle runs (ops_monitor).
"""

from printer.tracking.migrations import Migration

migration = Migration(
    version=52,
    description="Drop FK on tool_calls.cycle_id; rebuild table without it",
    sql="""\
CREATE TABLE tool_calls_new (
    id TEXT PRIMARY KEY,
    cycle_id TEXT,
    timestamp TEXT NOT NULL,
    tool_name TEXT NOT NULL,
    args_json TEXT NOT NULL DEFAULT '{}',
    duration_ms INTEGER NOT NULL,
    error TEXT,
    result_text TEXT,
    role TEXT NOT NULL DEFAULT 'agent',
    run_id TEXT DEFAULT '',
    subagent_name TEXT DEFAULT ''
);
INSERT INTO tool_calls_new (
    id, cycle_id, timestamp, tool_name, args_json, duration_ms,
    error, result_text, role, run_id, subagent_name
) SELECT
    id, cycle_id, timestamp, tool_name, args_json, duration_ms,
    error, result_text, role, run_id, subagent_name
FROM tool_calls;
DROP TABLE tool_calls;
ALTER TABLE tool_calls_new RENAME TO tool_calls;
CREATE INDEX IF NOT EXISTS idx_tool_calls_cycle_id ON tool_calls(cycle_id);
CREATE INDEX IF NOT EXISTS idx_tool_calls_run_id ON tool_calls(run_id);
CREATE INDEX IF NOT EXISTS idx_tool_calls_tool_name ON tool_calls(tool_name);
CREATE INDEX IF NOT EXISTS idx_tool_calls_timestamp ON tool_calls(timestamp DESC);
CREATE INDEX IF NOT EXISTS idx_tool_calls_subagent_name
    ON tool_calls(cycle_id, subagent_name);
""",
)

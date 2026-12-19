"""Re-cover the /tools usage stats: add ``refused, benign`` to the m0067 indexes.

The real-error predicate gained both columns after m0067, so the stats stopped
being index-covered and read every tool_calls row's overflow pages, seconds per
read on a large table. One-time cost: two full passes over tool_calls.
"""

from printer.tracking.migrations import Migration

migration = Migration(
    version=97,
    description="Cover refused/benign in the tool_calls stats indexes",
    sql="""\
DROP INDEX IF EXISTS idx_tool_calls_tool_stats;
CREATE INDEX idx_tool_calls_tool_stats
ON tool_calls(tool_name, timestamp, duration_ms, error, refused, benign);
DROP INDEX IF EXISTS idx_tool_calls_subagent_stats;
CREATE INDEX idx_tool_calls_subagent_stats
ON tool_calls(timestamp, subagent_name, role, cycle_id, error, refused, benign);
""",
)

"""Agent feedback persistence."""

from printer.tracking.migrations import Migration

_SQL = """
CREATE TABLE IF NOT EXISTS agent_feedback (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    cycle_id TEXT,
    strategy_name TEXT NOT NULL,
    category TEXT NOT NULL,
    message TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_agent_feedback_session ON agent_feedback(session_id);
"""

migration = Migration(version=18, description="Agent feedback persistence", sql=_SQL)

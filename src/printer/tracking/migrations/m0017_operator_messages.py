"""Operator-to-agent messaging channel."""

from printer.tracking.migrations import Migration

_SQL = """
CREATE TABLE IF NOT EXISTS operator_messages (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    message TEXT NOT NULL,
    created_at TEXT NOT NULL,
    acknowledged_cycle_id TEXT
);
CREATE INDEX IF NOT EXISTS idx_operator_messages_session ON operator_messages(session_id);
"""

migration = Migration(version=17, description="Operator-to-agent messaging channel", sql=_SQL)

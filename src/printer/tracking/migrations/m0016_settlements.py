"""Track prediction market settlements for round-trip metrics."""

from printer.tracking.migrations import Migration

_SQL = """
CREATE TABLE IF NOT EXISTS settlements (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    qty TEXT NOT NULL,
    avg_entry_price TEXT NOT NULL,
    settlement_price TEXT NOT NULL,
    fee TEXT NOT NULL DEFAULT '0',
    pnl TEXT NOT NULL,
    market_result TEXT,
    settled_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_settlements_session ON settlements(session_id);
"""

migration = Migration(version=16, description="Track prediction market settlements", sql=_SQL)

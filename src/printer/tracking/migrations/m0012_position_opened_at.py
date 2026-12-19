"""Add opened_at column and fill_events table."""

from printer.tracking.migrations import Migration

migration = Migration(
    version=12,
    description="Add opened_at to session_positions; create fill_events table",
    sql="""\
ALTER TABLE session_positions ADD COLUMN opened_at TEXT;
UPDATE session_positions SET opened_at = updated_at WHERE opened_at IS NULL;

CREATE TABLE IF NOT EXISTS fill_events (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    order_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    side TEXT NOT NULL,
    fill_qty TEXT NOT NULL,
    fill_price TEXT NOT NULL,
    total_filled_qty TEXT NOT NULL,
    total_qty TEXT NOT NULL,
    order_type TEXT NOT NULL DEFAULT 'market',
    limit_price TEXT,
    timestamp TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_fill_events_session_ts
ON fill_events(session_id, timestamp);
""",
)

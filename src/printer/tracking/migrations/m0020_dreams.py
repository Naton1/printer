"""Dreams table — tracks dreamer runs for dashboard monitoring."""

from printer.tracking.migrations import Migration

migration = Migration(
    version=20,
    description="Add dreams table for dreamer run history",
    sql="""\
CREATE TABLE IF NOT EXISTS dreams (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    cycle_id TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'running',
    started_at TEXT NOT NULL,
    ended_at TEXT,
    duration_ms INTEGER,
    assessment TEXT,
    learnings_json TEXT,
    error TEXT,
    delivered_at TEXT,
    cycle_count_at_dream INTEGER DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_dreams_session ON dreams(session_id);
""",
)

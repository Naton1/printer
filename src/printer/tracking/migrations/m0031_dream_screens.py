"""Add dream_screens table for screen decision audit trail."""

from printer.tracking.migrations import Migration

migration = Migration(
    version=31,
    description="Add dream_screens table for screen decision audit trail",
    sql="""\
CREATE TABLE dream_screens (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    cycle_id TEXT NOT NULL,
    approved INTEGER NOT NULL DEFAULT 0,
    reason TEXT NOT NULL DEFAULT '',
    duration_ms INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);
CREATE INDEX idx_ds_session ON dream_screens (session_id, created_at DESC);
""",
)

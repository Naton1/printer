"""Add research_memory_history table for light dream audit trail."""

from printer.tracking.migrations import Migration

migration = Migration(
    version=29,
    description="Add research_memory_history table for light dream runs",
    sql="""\
CREATE TABLE research_memory_history (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    cycle_id TEXT NOT NULL,
    cycle_number INTEGER NOT NULL,
    content TEXT NOT NULL,
    duration_ms INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);
CREATE INDEX idx_rmh_session ON research_memory_history (session_id, created_at DESC);
""",
)

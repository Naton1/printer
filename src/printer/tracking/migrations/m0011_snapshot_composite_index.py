"""Add composite index for portfolio_snapshots window query."""

from printer.tracking.migrations import Migration

migration = Migration(
    version=11,
    description="Composite index on portfolio_snapshots(session_id, timestamp DESC)",
    sql="""\
CREATE INDEX IF NOT EXISTS idx_portfolio_snapshots_session_ts
ON portfolio_snapshots(session_id, timestamp DESC);
DROP INDEX IF EXISTS idx_portfolio_snapshots_session;
""",
)

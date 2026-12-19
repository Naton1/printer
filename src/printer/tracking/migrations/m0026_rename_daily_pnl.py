"""Rename misleading daily_pnl column to total_pnl on portfolio_snapshots."""

from printer.tracking.migrations import Migration

migration = Migration(
    version=26,
    description="Rename daily_pnl to total_pnl on portfolio_snapshots",
    sql="ALTER TABLE portfolio_snapshots RENAME COLUMN daily_pnl TO total_pnl;",
)

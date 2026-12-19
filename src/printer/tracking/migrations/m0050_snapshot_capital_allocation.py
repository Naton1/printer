"""Add capital_allocation column to portfolio_snapshots.

Lets us detect mid-session capital changes: when this differs between
consecutive snapshots, the operator added or removed capital. Nullable —
the broker-fallback path doesn't have a virtual allocation.
"""

from printer.tracking.migrations import Migration

migration = Migration(
    version=50,
    description="Add capital_allocation column to portfolio_snapshots",
    sql="ALTER TABLE portfolio_snapshots ADD COLUMN capital_allocation TEXT;",
)

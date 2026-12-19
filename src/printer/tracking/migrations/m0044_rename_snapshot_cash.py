"""Rename misleading portfolio_snapshots.cash to buying_power.

The column has always held the broker's buying_power (for Alpaca: cash +
margin; for Kalshi: settled balance), not settled cash. Rename to match
what the value actually represents.

Paired with m0045, which adds a new ``cash`` column for settled cash.
"""

from printer.tracking.migrations import Migration

migration = Migration(
    version=44,
    description="Rename portfolio_snapshots.cash to buying_power",
    sql="ALTER TABLE portfolio_snapshots RENAME COLUMN cash TO buying_power;",
)

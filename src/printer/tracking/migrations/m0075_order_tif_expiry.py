"""Add time_in_force, expires_at, and extended_hours to orders.

Broker-reported audit fields recorded at placement so the read tools can
answer protective-order audits (bracket legs inherit the parent's TIF and
Alpaca refuses TIF changes on advanced orders — without these columns the
only place TIF ever appeared was the placement response). Reconciliation
backfills NULLs on still-open orders placed before this migration; historical
terminal rows stay NULL (rendered as unknown).
"""

from printer.tracking.migrations import Migration

migration = Migration(
    version=75,
    description="Add time_in_force, expires_at, and extended_hours to orders",
    sql="""\
ALTER TABLE orders ADD COLUMN time_in_force TEXT;
ALTER TABLE orders ADD COLUMN expires_at TEXT;
ALTER TABLE orders ADD COLUMN extended_hours INTEGER;
""",
)

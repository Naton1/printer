"""Rename broker column to market and update enum values."""

from printer.tracking.migrations import Migration

migration = Migration(
    version=8,
    description="Rename broker column to market, update alpaca->stocks and kalshi->events",
    sql="""\
ALTER TABLE sessions RENAME COLUMN broker TO market;
UPDATE sessions SET market = 'stocks' WHERE market = 'alpaca';
UPDATE sessions SET market = 'events' WHERE market = 'kalshi';
""",
)

"""Rename market='events' rows to market='prediction' after MarketType enum rename."""

from printer.tracking.migrations import Migration

migration = Migration(
    version=57,
    description="Rename market 'events' -> 'prediction' after MarketType enum rename",
    sql="UPDATE sessions SET market = 'prediction' WHERE market = 'events';",
)

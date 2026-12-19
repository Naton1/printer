"""Add indexes for cross-session ORDER BY queries on orders and fill_events."""

from printer.tracking.migrations import Migration

migration = Migration(
    version=40,
    description="Add indexes for cross-session order/fill queries",
    sql="""\
CREATE INDEX IF NOT EXISTS idx_orders_created_at ON orders(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_fill_events_timestamp ON fill_events(timestamp DESC);
""",
)

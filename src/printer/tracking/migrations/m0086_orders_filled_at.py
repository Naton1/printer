"""orders.filled_at — when Printer recorded the order's last fill.

record_fill_atomic stamps it with the fill_events row, so round trips close at
the exit's fill time on every order read (bracket and OCO exit legs are placed
at entry). Backfilled from the fill journal; orders filled before the journal
existed stay NULL and fall back to placement time.
"""

from printer.tracking.migrations import Migration

migration = Migration(
    version=86,
    description="orders.filled_at, backfilled from fill_events",
    sql="""\
ALTER TABLE orders ADD COLUMN filled_at TEXT;
UPDATE orders SET filled_at = (
    SELECT MAX(f.timestamp) FROM fill_events f WHERE f.order_id = orders.order_id
);
""",
)

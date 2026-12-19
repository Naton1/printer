"""Track whether replaced orders had their broker fills verified."""

from printer.tracking.migrations import Migration

migration = Migration(
    version=13,
    description="Track whether replaced orders had their broker fills verified",
    sql="""\
ALTER TABLE orders ADD COLUMN replacement_fill_checked INTEGER NOT NULL DEFAULT 1;
UPDATE orders SET replacement_fill_checked = 0 WHERE status = 'replaced';
CREATE INDEX IF NOT EXISTS idx_orders_unchecked_replaced
ON orders(status, replacement_fill_checked) WHERE status = 'replaced';
""",
)

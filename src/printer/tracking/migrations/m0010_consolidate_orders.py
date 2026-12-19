"""Consolidate order_logs + vbook_orders into a single 'orders' table."""

from printer.tracking.migrations import Migration

migration = Migration(
    version=10,
    description="Rename vbook_orders to orders, add cycle_id index",
    sql="""\
ALTER TABLE vbook_orders RENAME TO orders;
DROP INDEX IF EXISTS idx_vbook_orders_session;
DROP INDEX IF EXISTS idx_vbook_orders_parent;
CREATE INDEX IF NOT EXISTS idx_orders_session ON orders (session_id);
CREATE INDEX IF NOT EXISTS idx_orders_parent ON orders (parent_order_id);
CREATE INDEX IF NOT EXISTS idx_orders_cycle_id ON orders (cycle_id);
DROP TABLE IF EXISTS order_logs;
""",
)

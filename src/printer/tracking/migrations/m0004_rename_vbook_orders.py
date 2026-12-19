"""Rename session_order_map to vbook_orders."""

from printer.tracking.migrations import Migration

migration = Migration(
    version=4,
    description="Rename session_order_map to vbook_orders",
    sql="""\
ALTER TABLE session_order_map RENAME TO vbook_orders;
DROP INDEX IF EXISTS idx_session_order_map_session;
CREATE INDEX IF NOT EXISTS idx_vbook_orders_session ON vbook_orders (session_id);
""",
)

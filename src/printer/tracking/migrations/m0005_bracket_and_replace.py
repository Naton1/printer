"""Add bracket order and replacement tracking columns to vbook_orders."""

from printer.tracking.migrations import Migration

migration = Migration(
    version=5,
    description="Add parent_order_id and order_class to vbook_orders",
    sql="""\
ALTER TABLE vbook_orders ADD COLUMN parent_order_id TEXT;
ALTER TABLE vbook_orders ADD COLUMN order_class TEXT DEFAULT 'simple';
CREATE INDEX IF NOT EXISTS idx_vbook_orders_parent ON vbook_orders (parent_order_id);
""",
)

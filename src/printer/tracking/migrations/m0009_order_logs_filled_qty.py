"""Add filled_qty column to order_logs for partial fill tracking."""

from printer.tracking.migrations import Migration

migration = Migration(
    version=9,
    description="Add filled_qty to order_logs",
    sql="ALTER TABLE order_logs ADD COLUMN filled_qty TEXT;",
)

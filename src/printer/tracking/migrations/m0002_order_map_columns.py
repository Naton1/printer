"""Add order_type, limit_price, cycle_id to session_order_map."""

from printer.tracking.migrations import Migration

migration = Migration(
    version=2,
    description="Add order_type, limit_price, cycle_id to session_order_map",
    sql="""\
ALTER TABLE session_order_map ADD COLUMN order_type TEXT;
ALTER TABLE session_order_map ADD COLUMN limit_price TEXT;
ALTER TABLE session_order_map ADD COLUMN cycle_id TEXT;
""",
)

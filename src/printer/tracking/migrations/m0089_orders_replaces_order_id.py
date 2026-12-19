"""orders.replaces_order_id — the order a replacement re-prices.

A replace inserts a new row for the same intent on new terms; the link lets
readers tell a re-price from a new placement. Rows written before this column
stay NULL.
"""

from printer.tracking.migrations import Migration

migration = Migration(
    version=89,
    description="orders.replaces_order_id",
    sql="ALTER TABLE orders ADD COLUMN replaces_order_id TEXT;\n",
)

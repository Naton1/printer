"""Add stop_price and trail_percent to orders table."""

from printer.tracking.migrations import Migration

migration = Migration(
    version=14,
    description="Add stop_price and trail_percent to orders table",
    sql="""\
ALTER TABLE orders ADD COLUMN stop_price REAL;
ALTER TABLE orders ADD COLUMN trail_percent REAL;
""",
)

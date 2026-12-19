"""No schema change."""

from printer.tracking.migrations import Migration

migration = Migration(
    version=85,
    description="No-op",
    sql="SELECT 1;",
)

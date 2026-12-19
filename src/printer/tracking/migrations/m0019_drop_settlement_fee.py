"""Drop fee column from settlements — fees are tracked at the fill level."""

from printer.tracking.migrations import Migration

migration = Migration(
    version=19,
    description="Drop fee column from settlements",
    sql="ALTER TABLE settlements DROP COLUMN fee;",
)

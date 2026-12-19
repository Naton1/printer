"""Store the reason a dream was triggered (screen verdict or automatic)."""

from printer.tracking.migrations import Migration

migration = Migration(
    version=28,
    description="Add reason column to dreams table",
    sql="ALTER TABLE dreams ADD COLUMN reason TEXT DEFAULT '';",
)

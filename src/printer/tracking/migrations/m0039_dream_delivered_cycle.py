"""Add delivered_cycle_id to dreams so we know which cycle received the findings."""

from printer.tracking.migrations import Migration

migration = Migration(
    version=39,
    description="Add delivered_cycle_id to dreams table",
    sql="""\
ALTER TABLE dreams ADD COLUMN delivered_cycle_id TEXT;
CREATE INDEX IF NOT EXISTS idx_dreams_delivered_cycle ON dreams(delivered_cycle_id);
""",
)

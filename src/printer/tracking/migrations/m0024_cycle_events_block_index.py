"""Add index on cycle_events(run_id, block_seq) for GROUP BY queries."""

from printer.tracking.migrations import Migration

migration = Migration(
    version=24,
    description="Add cycle_events block_seq index",
    sql="CREATE INDEX IF NOT EXISTS idx_cycle_events_block ON cycle_events(run_id, block_seq);",
)

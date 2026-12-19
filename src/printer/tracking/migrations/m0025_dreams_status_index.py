"""Add composite index on dreams(session_id, status) for filtered queries."""

from printer.tracking.migrations import Migration

migration = Migration(
    version=25,
    description="Add dreams session+status composite index",
    sql="CREATE INDEX IF NOT EXISTS idx_dreams_session_status ON dreams(session_id, status);",
)

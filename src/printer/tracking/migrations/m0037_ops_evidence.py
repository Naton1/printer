"""Add evidence column to ops_findings for structured supporting details."""

from printer.tracking.migrations import Migration

migration = Migration(
    version=37,
    description="Add evidence column to ops_findings",
    sql="ALTER TABLE ops_findings ADD COLUMN evidence TEXT;",
)

"""Rename agent_memory table to notes for clarity."""

from printer.tracking.migrations import Migration

migration = Migration(
    version=30,
    description="Rename agent_memory table to notes",
    sql="ALTER TABLE agent_memory RENAME TO notes;",
)

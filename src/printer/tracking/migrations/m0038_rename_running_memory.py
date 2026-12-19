"""Rename research_memory_history table to running_memory_history."""

from printer.tracking.migrations import Migration

migration = Migration(
    version=38,
    description="Rename research_memory_history to running_memory_history",
    sql="""\
ALTER TABLE research_memory_history RENAME TO running_memory_history;
""",
)

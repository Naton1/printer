"""Add prompt columns to research_memory_history and dream_screens for observability."""

from printer.tracking.migrations import Migration

migration = Migration(
    version=32,
    description="Add prompt columns to research_memory_history and dream_screens",
    sql="""\
ALTER TABLE research_memory_history ADD COLUMN prompt TEXT DEFAULT '';
ALTER TABLE dream_screens ADD COLUMN prompt TEXT DEFAULT '';
""",
)

"""Drop unused watcher_check_id column and index from tool_calls."""

from printer.tracking.migrations import Migration

migration = Migration(
    version=35,
    description="Drop unused watcher_check_id column and index from tool_calls",
    sql="""\
DROP INDEX IF EXISTS idx_tool_calls_watcher_check;
ALTER TABLE tool_calls DROP COLUMN watcher_check_id;
""",
)

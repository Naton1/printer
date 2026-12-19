"""Add generic run_id to tool_calls for sub-agent scoping."""

from printer.tracking.migrations import Migration

migration = Migration(
    version=33,
    description="Add run_id to tool_calls, backfill from watcher_check_id",
    sql="""\
ALTER TABLE tool_calls ADD COLUMN run_id TEXT DEFAULT '';
UPDATE tool_calls SET run_id = watcher_check_id WHERE watcher_check_id IS NOT NULL;
""",
)

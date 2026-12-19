"""Add expired_at to watchers and watcher_check_id to tool_calls."""

from printer.tracking.migrations import Migration

migration = Migration(
    version=6,
    description="Add watcher expired_at and tool_call watcher_check_id FK",
    sql="""\
ALTER TABLE watchers ADD COLUMN expired_at TEXT;
ALTER TABLE tool_calls ADD COLUMN watcher_check_id TEXT;
CREATE INDEX IF NOT EXISTS idx_tool_calls_watcher_check ON tool_calls(watcher_check_id);
""",
)

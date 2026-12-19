"""Add baseline to watchers and reason/error to watcher_checks."""

from printer.tracking.migrations import Migration

migration = Migration(
    version=7,
    description="Add watcher baseline and check reason/error columns",
    sql="""\
ALTER TABLE watchers ADD COLUMN baseline TEXT NOT NULL DEFAULT '';
ALTER TABLE watcher_checks ADD COLUMN reason TEXT NOT NULL DEFAULT '';
ALTER TABLE watcher_checks ADD COLUMN error TEXT;
""",
)

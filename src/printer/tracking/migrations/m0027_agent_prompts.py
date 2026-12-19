"""Store full prompts for dreamer and watcher agents."""

from printer.tracking.migrations import Migration

migration = Migration(
    version=27,
    description="Add prompt column to dreams and watcher_checks for observability",
    sql=(
        "ALTER TABLE dreams ADD COLUMN prompt TEXT DEFAULT '';\n"
        "ALTER TABLE watcher_checks ADD COLUMN prompt TEXT DEFAULT '';"
    ),
)

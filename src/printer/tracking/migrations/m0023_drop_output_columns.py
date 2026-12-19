"""Drop dead output columns — output now lives in cycle_events."""

from printer.tracking.migrations import Migration

migration = Migration(
    version=23,
    description="Drop dead output columns from cycles and watcher_checks",
    sql="""\
ALTER TABLE cycles DROP COLUMN output;
ALTER TABLE watcher_checks DROP COLUMN output;
""",
)

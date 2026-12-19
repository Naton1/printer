"""Expose ``session_id`` on the ``watcher_checks_full`` view.

The other ``*_full`` views (``cycles_full``, ``dream_screens_full``) surface
``agent_runs.session_id``, but ``watcher_checks_full`` omitted it — a real trap
for the ``query_database`` tool, where agents repeatedly guessed
``WHERE session_id = ...`` against this view and got "no such column".
"""

from printer.tracking.migrations import Migration

migration = Migration(
    version=66,
    description="Add session_id to the watcher_checks_full view",
    sql="""\
DROP VIEW IF EXISTS watcher_checks_full;
CREATE VIEW watcher_checks_full AS
SELECT wc.id, wc.watcher_id, wc.check_number, wc.triggered, wc.summary,
       wc.reason, wc.error,
       ar.session_id, ar.duration_ms, ar.started_at AS timestamp, ar.prompt
FROM watcher_checks wc JOIN agent_runs ar ON wc.id = ar.id;
""",
)

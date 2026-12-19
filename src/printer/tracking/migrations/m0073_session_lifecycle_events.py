"""Append-only record of session stops and resumes.

Session lifecycle lived entirely in mutable columns on ``sessions``
(``status``, ``ended_at``, ``next_wake_at``, ``restart_requested``), and
``reopen_session`` cleared all four at once.  A resumed session was therefore
byte-identical to one that had never stopped: a multi-day operator pause and a
missed wake on a session holding live positions were indistinguishable in the
database, and only the rotating log — roughly two weeks deep — could tell them
apart.

Two event types, because those are the two transitions that were destructive.
``reason`` carries the discrimination and is load-bearing rather than
decorative: every restart stops active sessions and auto-resumes them, so on
prod the great majority of rows here are ordinary deploy churn (``shutdown`` or
``reaped_on_boot``, then ``auto_resume_boot``).  Readers filter on it; a query
that ignores it will drown.  ``DEPLOY_CHURN_REASONS`` is that set.

``details`` records ``restart_requested`` as it stood at reap time — the one bit
distinguishing a clean deploy from a crash, and itself cleared by the reap.

Backfill seeds a ``stopped`` row for sessions currently stopped, from
``ended_at``.  Past resumes are unrecoverable: the fields that recorded them are
already gone.  Rows are never pruned — they are the audit record, and at a
handful of bytes per transition the table stays negligible.
"""

from printer.tracking.migrations import Migration

migration = Migration(
    version=73,
    description="Add session_lifecycle_events for auditable stop/resume history",
    sql="""\
CREATE TABLE session_lifecycle_events (
    id          TEXT PRIMARY KEY,
    session_id  TEXT NOT NULL,
    event       TEXT NOT NULL,
    reason      TEXT NOT NULL,
    cycle_count INTEGER NOT NULL DEFAULT 0,
    details     TEXT,
    created_at  TEXT NOT NULL
);

CREATE INDEX idx_session_lifecycle_session
    ON session_lifecycle_events(session_id, created_at);

INSERT INTO session_lifecycle_events
    (id, session_id, event, reason, cycle_count, details, created_at)
SELECT lower(hex(randomblob(6))), id, 'stopped', 'unknown_pre_migration',
       COALESCE(cycle_count, 0), NULL, ended_at
FROM sessions
WHERE status = 'stopped' AND ended_at IS NOT NULL;
""",
)

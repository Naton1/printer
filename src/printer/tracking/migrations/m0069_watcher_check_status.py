"""Make ``WatcherCheckStatus`` usable as the one answer to "did this check fail".

The enum is written to ``agent_runs.status`` on every watcher-check path, but two
things kept anything from reading it.

First, rows written before the semantic-status write landed (everything up to
2026-04) kept ``status='ok'`` even when the check recorded an error — 286 rows on
prod. ``/runs`` reads ``agent_runs.status`` directly, so those render as a dim
``OK`` there: a failed check displayed as a clean one. The first statement trues
them up from ``watcher_checks.error``, which has been correct throughout. It is
scoped to watcher-check ids so it cannot touch cycles or dreams, and it leaves
``cancelled`` alone — a check abandoned mid-shutdown is a benign interruption,
not a failure (see ``_failure_status`` in ``agents/role_run.py``).

Second, ``watcher_checks_full`` never selected ``status``, so the dashboard and
the stats aggregate each re-derived "failed" from ``error`` instead. The view now
carries it. ``error`` stays: the decision comes from ``status``, the message is
still what explains why.
"""

from printer.tracking.migrations import Migration

migration = Migration(
    version=69,
    description="Backfill watcher-check status and expose it on watcher_checks_full",
    sql="""\
UPDATE agent_runs SET status = 'error'
WHERE status = 'ok'
  AND id IN (SELECT id FROM watcher_checks WHERE error IS NOT NULL AND error != '');

DROP VIEW IF EXISTS watcher_checks_full;
CREATE VIEW watcher_checks_full AS
SELECT wc.id, wc.watcher_id, wc.check_number, wc.triggered, wc.summary,
       wc.reason, wc.error,
       ar.session_id, ar.status, ar.duration_ms, ar.started_at AS timestamp, ar.prompt
FROM watcher_checks wc JOIN agent_runs ar ON wc.id = ar.id;
""",
)

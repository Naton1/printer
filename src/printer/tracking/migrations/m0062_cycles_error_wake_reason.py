"""Surface why a cycle failed and what woke it.

Adds nullable ``error`` (the failure reason for a FAILED cycle) and
``wake_reason`` (the watcher trigger reason when a cycle was woken early) to
``cycles``, and recreates ``cycles_full`` to expose them so the dashboard can
show the reason on the cycle row/header instead of only in the event stream.
"""

from printer.tracking.migrations import Migration

migration = Migration(
    version=62,
    description="Add cycles.error and cycles.wake_reason for dashboard surfacing",
    sql="""\
ALTER TABLE cycles ADD COLUMN error TEXT;
ALTER TABLE cycles ADD COLUMN wake_reason TEXT;
DROP VIEW IF EXISTS cycles_full;
CREATE VIEW cycles_full AS
SELECT c.id, c.harness, c.model, c.agent_role, c.strategy_name,
       c.config_snapshot, c.next_wake_at, c.structured_output,
       c.error, c.wake_reason,
       ar.session_id, ar.started_at, ar.ended_at, ar.status, ar.prompt
FROM cycles c JOIN agent_runs ar ON c.id = ar.id;
""",
)

"""Drop the write-only ``cycle_count_at_dream`` watermark from dreams.

The dream gate now measures review windows directly from cycle rows
(``count_cycle_outcomes`` anchored on the review's ``cycle_id``), so the
finished-cycle count persisted at dream time lost its last reader.  The
column had already taxed two migrations (m0063, m0065) with correlated
trueing UPDATEs every time cycle-status semantics changed — a read-time
derivation can't go stale, a persisted watermark must be maintained forever.

The ``dreams_full`` view is rebuilt without the column; readers use
``SELECT *`` against it, so the column must leave the view in the same
migration that drops it.

Rolling back past this deploy breaks the dream reader: the older
``row_to_dream`` converter expects the column in every ``dreams_full`` row.
Same exposure class as m0070.
"""

from printer.tracking.migrations import Migration

migration = Migration(
    version=74,
    description="Drop write-only cycle_count_at_dream column and rebuild dreams_full",
    sql="""\
DROP VIEW dreams_full;
ALTER TABLE dreams DROP COLUMN cycle_count_at_dream;
CREATE VIEW dreams_full AS
SELECT d.id, d.assessment, d.learnings_json, d.error,
       d.delivered_at, d.delivered_cycle_id, d.reason,
       ar.session_id, ar.cycle_id, ar.status, ar.started_at, ar.ended_at,
       ar.duration_ms, ar.prompt
FROM dreams d JOIN agent_runs ar ON d.id = ar.id;
""",
)

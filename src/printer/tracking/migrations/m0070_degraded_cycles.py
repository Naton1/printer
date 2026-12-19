"""Reclassify salvaged cycles from ``failed`` to ``degraded``.

A cycle where the agent submitted its report and the harness then died on
teardown (timeout/stall) used to be persisted as ``status='failed'`` carrying a
valid ``structured_output``. That conflated a finished turn with a session
failure, and downstream that suppressed the watcher the cycle had asked for.
New cycles get the distinct status at write time; this backfills prior rows by
the one unambiguous marker — a report is present.

No dream-watermark trueing here, unlike m0063/m0065: DEGRADED and FAILED are
both in ``FINISHED_CYCLE_STATUSES``, so ``count_completed_cycles`` is unchanged
by the reclassification and ``cycle_count_at_dream`` stays correct.

Historical ``rate_limited`` rows that also carry a report are deliberately left
alone. Flipping those *would* move them into the finished set and require the
watermark arithmetic above; they age out instead.

Cancelled and restart-interrupted cycles are excluded too, even when they
salvaged a report: the cancel path writes FAILED directly rather than through
``_persist_cycle_outcome``, so flipping them here would leave history
disagreeing with every row written from now on.

Rolling back past this deploy leaves ``'degraded'`` rows that the older
``CycleStatus`` can't parse, and ``_build_session_context`` reads the newest row
every cycle — so a rollback wedges the affected sessions, not just the
dashboard. Same exposure m0063 took on introducing ``'rate_limited'``.
"""

from printer.tracking.migrations import Migration

migration = Migration(
    version=70,
    description="Backfill salvaged cycles from 'failed' to 'degraded'",
    sql="""\
UPDATE agent_runs SET status = 'degraded'
WHERE status = 'failed'
  AND id IN (
    SELECT id FROM cycles
    WHERE structured_output IS NOT NULL AND structured_output != ''
      AND COALESCE(error, '') NOT IN ('Cycle cancelled', 'Interrupted by system restart')
  );
""",
)

"""Reclassify historical custom_openai usage-limit aborts as ``rate_limited``.

The custom_openai provider used to classify a usage cap delivered under a
non-429 status as a generic failure, so those throttle cycles persisted
``status='failed'`` and counted toward the consecutive-failure auto-stop. m0063
backfilled the Claude rows and skipped these; the write-time classification is
fixed, and this backfills the prior rows.

The affected rows are the ones whose error starts ``Hit API usage limit``.
Scoping the match to ``harness='custom_openai'`` keeps it off the rows m0063
handled.

The first statement trues up dream watermarks the same way m0063 did — a
``rate_limited`` cycle is excluded from ``FINISHED_CYCLE_STATUSES``, so each
dream's ``cycle_count_at_dream`` must drop by the newly-excluded cycles that
finished before it, or the dreamer's "new cycles since last review" arithmetic
goes negative. It runs BEFORE the reclassification and counts the rows still
``status='failed'`` that are about to flip — counting the pre-flip status (rather
than the post-flip ``rate_limited``) avoids double-subtracting any cycle that was
already ``rate_limited`` before this migration.
"""

from printer.tracking.migrations import Migration

migration = Migration(
    version=65,
    description="Backfill custom_openai usage-limit aborts from 'failed' to 'rate_limited'",
    sql="""\
UPDATE dreams SET cycle_count_at_dream = cycle_count_at_dream - (
    SELECT COUNT(*) FROM agent_runs cyc
    JOIN cycles c ON c.id = cyc.id
    WHERE cyc.agent_type = 'agent'
      AND cyc.status = 'failed'
      AND c.harness = 'custom_openai'
      AND c.error LIKE 'Hit API usage limit%'
      AND cyc.session_id = (SELECT dr.session_id FROM agent_runs dr WHERE dr.id = dreams.id)
      AND cyc.ended_at <= (SELECT dr.started_at FROM agent_runs dr WHERE dr.id = dreams.id)
)
WHERE cycle_count_at_dream IS NOT NULL;

UPDATE agent_runs SET status = 'rate_limited'
WHERE status = 'failed'
  AND id IN (
    SELECT id FROM cycles
    WHERE harness = 'custom_openai'
      AND error LIKE 'Hit API usage limit%'
  );
""",
)

"""Reclassify historical rate-limit cycle aborts as ``rate_limited``.

Rate-limit mid-stream aborts used to be persisted as ``status='failed'``,
conflating provider throttling with genuine session failures in
dashboards and ops scans. New cycles get the distinct status at write time;
this backfills prior rows by matching the harness error phrasings. Codex
rows store the provider message verbatim and can't be matched reliably —
they keep ``failed`` and age out.

The second statement trues up dream watermarks: ``cycle_count_at_dream`` was
recorded while throttle rows still counted as finished cycles, so after the
reclassification each dream's watermark must drop by the session's
``rate_limited`` cycles that finished before it — otherwise the dreamer's
"new cycles since last review" arithmetic goes negative.
"""

from printer.tracking.migrations import Migration

migration = Migration(
    version=63,
    description="Backfill rate-limit cycle aborts from 'failed' to 'rate_limited'",
    sql="""\
UPDATE agent_runs SET status = 'rate_limited'
WHERE status = 'failed'
  AND id IN (
    SELECT id FROM cycles
    WHERE error LIKE '%(rate_limit) mid-stream'
       OR error LIKE '%(rate_limit_error) mid-stream'
       OR error = 'rate limit during cycle'
  );

UPDATE dreams SET cycle_count_at_dream = cycle_count_at_dream - (
    SELECT COUNT(*) FROM agent_runs cyc
    WHERE cyc.agent_type = 'agent'
      AND cyc.status = 'rate_limited'
      AND cyc.session_id = (SELECT dr.session_id FROM agent_runs dr WHERE dr.id = dreams.id)
      AND cyc.ended_at <= (SELECT dr.started_at FROM agent_runs dr WHERE dr.id = dreams.id)
)
WHERE cycle_count_at_dream IS NOT NULL;
""",
)

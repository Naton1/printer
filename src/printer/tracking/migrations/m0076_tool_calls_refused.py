"""Mark designed refusals on tool_calls so error rates stop counting them.

Budget/deadline middleware writes refused calls into tool_calls.error by design
(refusal-thrash must stay visible), but with no marker they dominated error
aggregates — ~51% of a recent 14-day window's "errors" were policy refusals.

The backfill matches the current refusal prose AND duration_ms = 0, in that
order of intent: the prefix is the discriminator, duration_ms = 0 is only a
cross-check. Do not widen to duration_ms alone — risk rejections also write
duration_ms = 0 with a populated error and must stay counted as errors.
Refusal prose from before its last rewrite (pre-2026-08-10) won't match and
stays counted; the recent series is what this repairs. Forward rows are
stamped programmatically and don't depend on prose.
"""

from printer.tracking.migrations import Migration

migration = Migration(
    version=76,
    description="Add tool_calls.refused and backfill from refusal prose",
    sql="""\
ALTER TABLE tool_calls ADD COLUMN refused INTEGER NOT NULL DEFAULT 0;
UPDATE tool_calls SET refused = 1
WHERE duration_ms = 0 AND error IS NOT NULL AND (
    error LIKE 'Research capacity for this run is spent%'
    OR error LIKE 'Your share of this run''s research capacity is spent%'
    OR error LIKE 'Your review time budget is nearly spent%'
);
""",
)

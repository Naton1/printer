"""Compact chunked cycle_events rows, then drop the vestigial ``block_seq`` column.

Pre-refactor, ``OutputBuffer`` flushed each text/thinking block as multiple
~200-char rows sharing one ``block_seq``; ``get_event_blocks`` reassembled
them via ``GROUP BY block_seq``. The atomic ``EventWriter`` rewrite emits one
row per logical block, so ``block_seq`` carries no information for new data.

This migration:

1. For each ``(run_id, block_seq)`` group with >1 row, concatenates content in
   ``seq`` order into the row with ``MIN(seq)`` and deletes the rest.
2. Drops the supporting index.
3. Drops the ``block_seq`` column.

Single-row groups (atomic events from after the refactor, or pre-refactor
blocks that happened to fit in one chunk) are left untouched.

GROUP_CONCAT ordering: SQLite preserves the inner subquery's ORDER BY through
the GROUP BY, which is the same pattern the production ``get_event_blocks``
query has relied on; see ``tracking/_events.py``.
"""

from printer.tracking.migrations import Migration

migration = Migration(
    version=60,
    description="Compact chunked cycle_events rows and drop block_seq",
    sql="""\
DROP TABLE IF EXISTS _compact_staging;

CREATE TEMP TABLE _compact_staging AS
SELECT
    run_id,
    block_seq,
    MIN(seq) AS keep_seq,
    GROUP_CONCAT(content, '') AS new_content
FROM (SELECT * FROM cycle_events ORDER BY run_id, block_seq, seq)
GROUP BY run_id, block_seq
HAVING COUNT(*) > 1;

-- Without this the correlated subqueries below full-scan the staging table once
-- per cycle_events row (rows x groups) — ~minutes on a large prod history.
CREATE INDEX _compact_staging_idx ON _compact_staging(run_id, block_seq);

UPDATE cycle_events
SET content = (
    SELECT new_content FROM _compact_staging s
    WHERE s.run_id = cycle_events.run_id
      AND s.block_seq = cycle_events.block_seq
)
WHERE EXISTS (
    SELECT 1 FROM _compact_staging s
    WHERE s.run_id = cycle_events.run_id
      AND s.block_seq = cycle_events.block_seq
      AND s.keep_seq = cycle_events.seq
);

DELETE FROM cycle_events
WHERE EXISTS (
    SELECT 1 FROM _compact_staging s
    WHERE s.run_id = cycle_events.run_id
      AND s.block_seq = cycle_events.block_seq
      AND s.keep_seq != cycle_events.seq
);

DROP TABLE _compact_staging;

DROP INDEX IF EXISTS idx_cycle_events_block;
ALTER TABLE cycle_events DROP COLUMN block_seq;
""",
)

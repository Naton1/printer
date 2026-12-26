"""fee_corrections.fee_in_base_before / fee_in_base_after, and both journals by order.

A crypto buy's fee is taken in the coin. Its true-up to the broker's fee records
moves the position by the coin fee booked less the broker's, at kept cost basis,
and journals both amounts here; ``fees_before`` equals ``fees_after``, since no
dollars move. Both columns are NULL on a dollar correction, and nothing is
backfilled.

``idx_fill_events_session_order`` and ``idx_fee_corrections_session_order`` serve
the reads of one order's rows: the fees a replacement opened with, and a buy's
booked coin fee and first fill.

Rolling back past this leaves the columns unread: an older build's ledger check
reports a mismatch on every coin-corrected position, flat ones included, and its
round trips are off by the corrected coin. Rolling forward again clears both; the
rows are intact.
"""

from printer.tracking.migrations import Migration

migration = Migration(
    version=107,
    description="fee_corrections.fee_in_base_before/after, fill and fee journal order indexes",
    sql="""\
ALTER TABLE fee_corrections ADD COLUMN fee_in_base_before TEXT;
ALTER TABLE fee_corrections ADD COLUMN fee_in_base_after TEXT;
CREATE INDEX IF NOT EXISTS idx_fill_events_session_order
    ON fill_events(session_id, order_id, timestamp);
CREATE INDEX IF NOT EXISTS idx_fee_corrections_session_order
    ON fee_corrections(session_id, order_id, corrected_at);
""",
)

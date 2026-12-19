"""Corporate-action position adjustments journal + operator message source.

Splits change broker qty/basis out-of-band; the virtual book must follow via a
journaled adjustment (never a raw ledger edit) so the ledger replay invariant
holds. UNIQUE(session_id, symbol, corporate_action_id) makes application
idempotent — a partially-applied multi-session action can be retried safely.

operator_messages.source distinguishes system notices (e.g. "your position was
adjusted for a split") from human operator messages in the agent prompt.
"""

from printer.tracking.migrations import Migration

_SQL = """\
CREATE TABLE IF NOT EXISTS position_adjustments (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    kind TEXT NOT NULL,
    old_rate TEXT NOT NULL,
    new_rate TEXT NOT NULL,
    qty_before TEXT NOT NULL,
    qty_after TEXT NOT NULL,
    avg_entry_before TEXT NOT NULL,
    avg_entry_after TEXT NOT NULL,
    source TEXT NOT NULL,
    corporate_action_id TEXT NOT NULL,
    note TEXT,
    adjusted_at TEXT NOT NULL,
    UNIQUE(session_id, symbol, corporate_action_id)
);
CREATE INDEX IF NOT EXISTS idx_position_adjustments_session
ON position_adjustments(session_id, adjusted_at);
ALTER TABLE operator_messages ADD COLUMN source TEXT NOT NULL DEFAULT 'operator';
"""

migration = Migration(
    version=78,
    description="Create position_adjustments journal; add operator_messages.source",
    sql=_SQL,
)

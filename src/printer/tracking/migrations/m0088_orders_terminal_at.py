"""orders.terminal_at — when the order first reached a terminal status.

``updated_at`` moves on later writes too (fill-price corrections, replacement
bookkeeping), so it can't place the transition in time. Backfilled with the
best history holds: the last fill for filled orders, ``updated_at`` otherwise.
Code from before this migration doesn't stamp it: after a rollback past it,
re-run the UPDATE below for rows still NULL.
"""

from printer.tracking.migrations import Migration

migration = Migration(
    version=88,
    description="orders.terminal_at, backfilled",
    sql="""\
ALTER TABLE orders ADD COLUMN terminal_at TEXT;
UPDATE orders SET terminal_at = CASE
    WHEN status IN ('filled', 'executed') THEN COALESCE(filled_at, updated_at)
    ELSE updated_at
END
WHERE status IN (
    'filled', 'canceled', 'expired', 'rejected', 'failed', 'replaced',
    'done_for_day', 'suspended', 'stopped', 'executed'
);
""",
)

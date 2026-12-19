"""instance_state — the trading mode the database's state belongs to.

Books, open orders and account-wide totals describe one broker account, and paper
and live are different accounts. Backfilled from the latest cycle that recorded a
mode; a database with no such cycle stays empty, for its first boot to record.
"""

from printer.tracking.migrations import Migration

migration = Migration(
    version=104,
    description="instance_state.trading_mode, backfilled from the latest cycle",
    sql="""\
CREATE TABLE instance_state (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    trading_mode TEXT NOT NULL
);
INSERT INTO instance_state (id, trading_mode)
SELECT 1, CASE WHEN json_valid(config_snapshot)
               THEN json_extract(config_snapshot, '$.trading_mode') END AS mode
FROM cycles_full
WHERE mode IS NOT NULL ORDER BY started_at DESC LIMIT 1;
""",
)

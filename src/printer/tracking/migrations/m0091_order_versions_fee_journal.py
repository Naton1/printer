"""order_versions, fill_events.fee / fee_in_base, fee_corrections — the order and fee journals.

``orders`` rows are rewritten in place (status transitions, fills, trailing-stop
walks, fee true-ups), so a past order state was gone. From now on the store
archives an order's prior row into ``order_versions`` in the same transaction
as every orders UPDATE, stamped ``superseded_at`` with that write's own time;
an order's state at T is the version valid then. Each orders column is
mirrored with its definition; the archive copies the columns the two tables
share in the live schema.

``fill_events.fee`` is the USD fee a fill took from realized P&L and
``fee_in_base`` the base-asset fee it was charged; NULL means not journaled
(fills recorded before this migration, or by code that predates it).
``fee_corrections`` journals each broker fee true-up, which doesn't bump
``orders.updated_at``: the order's fees before and after, realized P&L moving
by the difference.

DDL only: nothing is backfilled (open statuses and stop walks were never
recorded, multi-fill fees can't be split, correction times are unknown).
Rolling back past this leaves the tables and columns inert: old code writes
NULL fees and no versions or corrections. The ledger replay carries whatever
of an order's fees its journals miss as a residual, and the slice treats a
version gap as unrecorded history.

Convention for later migrations: a corrective data migration that rewrites
orders rows archives their pre-images into order_versions first, stamping
``superseded_at`` as ``strftime('%Y-%m-%dT%H:%M:%f','now') || '000+00:00'``;
a column added to orders is added to order_versions too, with the same definition.
"""

from printer.tracking.migrations import Migration

migration = Migration(
    version=91,
    description="order_versions, fill_events.fee/fee_in_base, fee_corrections",
    sql="""\
CREATE TABLE order_versions (
    id INTEGER PRIMARY KEY,
    superseded_at TEXT NOT NULL,
    order_id TEXT,
    client_order_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    strategy_name TEXT NOT NULL,
    symbol TEXT NOT NULL,
    side TEXT NOT NULL,
    qty TEXT NOT NULL,
    filled_qty TEXT NOT NULL DEFAULT '0',
    filled_avg_price TEXT,
    status TEXT NOT NULL DEFAULT 'submitted',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    total_fees TEXT NOT NULL DEFAULT '0',
    order_type TEXT,
    limit_price TEXT,
    cycle_id TEXT,
    parent_order_id TEXT,
    order_class TEXT DEFAULT 'simple',
    replacement_fill_checked INTEGER NOT NULL DEFAULT 1,
    stop_price REAL,
    trail_percent REAL,
    spread_group_id TEXT,
    thesis TEXT,
    invalidation TEXT,
    time_in_force TEXT,
    expires_at TEXT,
    extended_hours INTEGER,
    filled_at TEXT,
    terminal_at TEXT,
    replaces_order_id TEXT
);
CREATE INDEX idx_order_versions_order
    ON order_versions(session_id, order_id, superseded_at);

ALTER TABLE fill_events ADD COLUMN fee TEXT;
ALTER TABLE fill_events ADD COLUMN fee_in_base TEXT;

CREATE TABLE fee_corrections (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    order_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    fees_before TEXT NOT NULL,
    fees_after TEXT NOT NULL,
    corrected_at TEXT NOT NULL
);
CREATE INDEX idx_fee_corrections_session
    ON fee_corrections(session_id, corrected_at);
""",
)

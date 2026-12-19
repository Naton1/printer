"""Dividend income journal: broker payments and the session credits they made.

income_activities records each broker income payment exactly once, including those that
credit no session, so they alert once. income_credits is the per-session journal the
ledger replay check reads: realized P&L moves by ``amount`` at ``credited_at``.

Rolling back past this: older code boots on this schema, but its ledger check doesn't
know income_credits, so every discovered session with a credited symbol in its book
reports a realized_pnl mismatch of exactly its credits (warning alerts, hourly per
session) until rolled forward. Payments made during the rollback are credited on
roll-forward.
"""

from printer.tracking.migrations import Migration

migration = Migration(
    version=99,
    description="income_activities and income_credits, the dividend income journal",
    sql="""\
CREATE TABLE income_activities (
    activity_id TEXT PRIMARY KEY,
    activity_type TEXT NOT NULL,
    symbol TEXT,
    pay_date TEXT NOT NULL,
    record_date TEXT,
    account_qty TEXT,
    net_amount TEXT NOT NULL,
    per_share_amount TEXT,
    status TEXT NOT NULL,           -- matched | mismatch | unowned | unattributed
    description TEXT NOT NULL,
    processed_at TEXT NOT NULL
);

CREATE TABLE income_credits (
    id TEXT PRIMARY KEY,
    activity_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    qty TEXT NOT NULL,              -- signed shares held at the record-date cutoff
    amount TEXT NOT NULL,           -- signed USD added to realized
    credited_at TEXT NOT NULL,
    UNIQUE(activity_id, session_id)
);
CREATE INDEX idx_income_credits_session
    ON income_credits(session_id, credited_at);
""",
)

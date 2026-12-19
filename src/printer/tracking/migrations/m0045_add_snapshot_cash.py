"""Add a dedicated cash column to portfolio_snapshots.

Paired with m0044, which renamed the old ``cash`` (actually buying_power)
to ``buying_power``.  This migration introduces a fresh ``cash`` column
for settled cash so the margin gap is visible (cash < buying_power ⇒
margin in use).  For prediction brokers with no margin, cash == buying_power.

Existing rows get ``cash = buying_power`` — pre-migration snapshots didn't
track settled cash separately, so falling back to the buying-power figure
is the least-wrong default (and matches the prediction-broker semantics).
New rows always populate it via ``log_portfolio_snapshot``.
"""

from printer.tracking.migrations import Migration

migration = Migration(
    version=45,
    description="Add cash column to portfolio_snapshots",
    sql="""\
ALTER TABLE portfolio_snapshots ADD COLUMN cash TEXT NOT NULL DEFAULT '0';
UPDATE portfolio_snapshots SET cash = buying_power;
""",
)

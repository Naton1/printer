"""Add benchmark_symbol and benchmark_price columns to portfolio_snapshots.

Lets us compute alpha (strategy return vs. buy-and-hold of a benchmark like
SPY) by recording the benchmark price at the moment of each snapshot.  Both
nullable: snapshots logged before the feature shipped, events-only strategies
with no natural benchmark, and best-effort fetch failures all leave NULL.
"""

from printer.tracking.migrations import Migration

migration = Migration(
    version=51,
    description="Add benchmark columns to portfolio_snapshots",
    sql=(
        "ALTER TABLE portfolio_snapshots ADD COLUMN benchmark_symbol TEXT;"
        "ALTER TABLE portfolio_snapshots ADD COLUMN benchmark_price TEXT;"
    ),
)

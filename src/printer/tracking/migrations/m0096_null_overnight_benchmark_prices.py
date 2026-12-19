"""NULL stock benchmark prices stored from the overnight feed.

Snapshots priced the benchmark from the thin overnight feed 8pm-4am ET: a mid that
swung with its book and, on nights with no session, a frozen quote from the book
collapsing at the last 4am close (QQQ 726.00 against a real 707.875). Alpha sums
simple returns, so each flip leaves a residue that never ages out of an all-rows read.

Readers skip NULLs, and the consolidated quote barely moves in these hours, so dropping
the rows gives the curve the current price source would have stored. Crypto benchmarks
trade around the clock and stay.

Every priced row is from 2026-05 on, so 2026-11-01 06:00Z is the only clock change
between them.
"""

from printer.tracking.migrations import Migration

migration = Migration(
    version=96,
    description="NULL stock benchmark prices stored from the overnight feed",
    sql="""\
UPDATE portfolio_snapshots SET benchmark_price = NULL
WHERE benchmark_price IS NOT NULL
  AND benchmark_symbol NOT LIKE '%/%'
  AND (
    (timestamp < '2026-11-01T06:00' AND substr(timestamp, 12, 2) BETWEEN '00' AND '07')
    OR (timestamp >= '2026-11-01T06:00' AND substr(timestamp, 12, 2) BETWEEN '01' AND '08')
  );
""",
)

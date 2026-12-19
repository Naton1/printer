"""orders.risk_price: the price a working market buy reserves at.

The risk checks reserve each working buy's unfilled notional against the
session's caps until it fills. A buy with no limit or stop price (market,
notional) reserved nothing, so the next order's checks couldn't see it until
its fill was booked.

``risk_price`` is the per-position-unit price the placement risk check valued a
buy at (its limit, else the live mid), in ``limit_price``'s convention;
reservations fall back to it when the order has no limit or stop of its own.
A spread's first buy leg carries the spread's checked max loss per contract
of it instead, so a working spread reserves its max loss. NULL on sells, a
spread's other legs, and orders placed without a risk check (exit legs,
closes, recovered orphans).

DDL only: no stored data prices a working market buy, so nothing is
backfilled. Rolling back past this leaves the column inert.
"""

from printer.tracking.migrations import Migration

migration = Migration(
    version=101,
    description="orders.risk_price, the price a working market buy reserves at",
    sql="""\
ALTER TABLE orders ADD COLUMN risk_price TEXT;
ALTER TABLE order_versions ADD COLUMN risk_price TEXT;
""",
)

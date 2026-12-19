"""settlements.source and settlements.note: who recorded a settlement, and why.

A settlement was always automatic: a prediction market resolving, or an option
expiring. An operator can now record a position closed outside the product (on
the broker's own site) as a settlement at the price it filled, and a manual
correction to a book needs a durable record of who made it and why.

``source`` is NULL for an automatic settlement and ``operator`` for a recorded
one; ``note`` is the operator's text, NULL when none was given.

DDL only: every existing row is automatic, so nothing is backfilled. Rolling
back past this leaves both columns unread.
"""

from printer.tracking.migrations import Migration

migration = Migration(
    version=105,
    description="settlements.source and settlements.note, for settlements an operator records",
    sql="""\
ALTER TABLE settlements ADD COLUMN source TEXT;
ALTER TABLE settlements ADD COLUMN note TEXT;
""",
)

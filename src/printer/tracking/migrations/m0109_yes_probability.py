"""orders.yes_probability and prediction_markets: what the Forecasts tab scores.

``yes_probability`` is the chance, 0 to 1, that the order's market resolves YES,
on NO orders too; NULL when none was recorded. ``yes_probability_source`` is NULL
for a number the agent entered with the order, otherwise a short word for where a
number loaded afterwards came from. Such a number is scored and never shown to an
agent.

``prediction_markets`` holds the event and the result of each market such an order
was placed on, from the exchange's own market record: settlements cover only
positions held to the end. ``result`` is NULL until the market is finalized, then
the exchange's word, or '' if it gave none.

DDL only: no stored row holds a number to copy, so nothing is backfilled. Rolling
back past this leaves the columns and the table unread.
"""

from printer.tracking.migrations import Migration

migration = Migration(
    version=109,
    description="orders.yes_probability and its source, and prediction_markets' results",
    sql="""\
ALTER TABLE orders ADD COLUMN yes_probability REAL;
ALTER TABLE orders ADD COLUMN yes_probability_source TEXT;
ALTER TABLE order_versions ADD COLUMN yes_probability REAL;
ALTER TABLE order_versions ADD COLUMN yes_probability_source TEXT;
CREATE TABLE prediction_markets (
    ticker TEXT PRIMARY KEY,
    event_ticker TEXT NOT NULL,
    result TEXT
);
""",
)

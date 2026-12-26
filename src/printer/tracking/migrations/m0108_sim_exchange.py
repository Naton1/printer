"""sim_orders, sim_fills, sim_taken: the simulated Kalshi venue's own journal.

The venue keeps one account an instance, whose cash and positions are the sums of
``sim_fills``: a fill, or with no order_id a settlement, each with the dollars and the
YES-positive net contracts it moved. ``sim_orders`` rows carry how far each order has been
matched against the public trades (``tape_at``) and the size still ahead of it, so a
restart resumes them. ``sim_taken`` is what simulated orders took from the live order
book. All three stay empty on the demo exchange and in live trading.
"""

from printer.tracking.migrations import Migration

migration = Migration(
    version=108,
    description="simulated Kalshi venue: sim_orders, sim_fills, sim_taken",
    sql="""\
CREATE TABLE sim_orders (
    order_id TEXT PRIMARY KEY,
    client_order_id TEXT,
    ticker TEXT NOT NULL,
    action TEXT NOT NULL,
    side TEXT NOT NULL,
    yes_price TEXT NOT NULL,
    count TEXT NOT NULL,
    status TEXT NOT NULL,
    queue_ahead TEXT NOT NULL,
    tape_at TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX idx_sim_orders_working ON sim_orders(ticker) WHERE status = 'resting';
CREATE TABLE sim_fills (
    id INTEGER PRIMARY KEY,
    ticker TEXT NOT NULL,
    order_id TEXT,
    price TEXT NOT NULL,
    count TEXT NOT NULL,
    fee TEXT NOT NULL,
    maker INTEGER NOT NULL,
    filled_at TEXT NOT NULL,
    cash TEXT NOT NULL,
    position TEXT NOT NULL
);
CREATE INDEX idx_sim_fills_ticker ON sim_fills(ticker);
CREATE INDEX idx_sim_fills_order ON sim_fills(order_id);
CREATE TABLE sim_taken (
    ticker TEXT NOT NULL,
    book_side TEXT NOT NULL,
    price TEXT NOT NULL,
    count TEXT NOT NULL,
    PRIMARY KEY (ticker, book_side, price)
);
""",
)

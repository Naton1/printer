"""Add spread_group_id to orders table for multi-leg (mleg) order linkage.

Distinct from parent_order_id, which is used for OCO/bracket leg accounting
where rows sharing a parent are mutually exclusive (max remaining qty). Mleg
legs fill together, so they need their own grouping column to avoid
collapsing pending-sell math through OCO logic.

Currently write-only: place_spread_impl and orphan-recovery set it; nothing
reads ``WHERE spread_group_id = ?``. No index — we'll add one in the same
migration as the first reader (close-by-spread helper, dashboard grouping,
etc.) so we don't pay INSERT cost for an unused index.
"""

from printer.tracking.migrations import Migration

migration = Migration(
    version=55,
    description="Add spread_group_id to orders for mleg leg grouping",
    sql="""\
ALTER TABLE orders ADD COLUMN spread_group_id TEXT;
""",
)

"""Add thesis and invalidation to orders.

Immutable entry-time claims recorded at placement: why the trade (thesis)
and what would prove it wrong (invalidation). Never updated — the living
thesis evolves in the agent's notes; each subsequent order carries its own
snapshot. Replacements copy both from the replaced order.
"""

from printer.tracking.migrations import Migration

migration = Migration(
    version=64,
    description="Add thesis and invalidation to orders",
    sql="""\
ALTER TABLE orders ADD COLUMN thesis TEXT;
ALTER TABLE orders ADD COLUMN invalidation TEXT;
""",
)

"""Mark benign tool errors on tool_calls so error rates stop counting them.

Position lookups deliberately raise "No position in X" while flat (agents
poll it as a fill signal, and a zero-qty row reads as a ghost position), but
with no marker those rows dominated the position tools' error aggregates
(100% of their "errors"; ~18% of fleet-wide tool errors). Forward rows are
stamped programmatically via BenignToolError; the backfill repairs history.

The backfill is scoped to the getter tools by name: close_position writes the
same "No position in X" prose and that IS a real error (closing a position
that doesn't exist), so it must stay counted.
"""

from printer.tracking.migrations import Migration

migration = Migration(
    version=79,
    description="Add tool_calls.benign and backfill flat-position lookups",
    sql="""\
ALTER TABLE tool_calls ADD COLUMN benign INTEGER NOT NULL DEFAULT 0;
UPDATE tool_calls SET benign = 1
WHERE error LIKE 'No position in %' AND tool_name IN (
    'get_stock_position', 'get_crypto_position',
    'get_option_position', 'get_prediction_position'
);
""",
)

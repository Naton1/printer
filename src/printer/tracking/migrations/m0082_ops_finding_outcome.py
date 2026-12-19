"""Operator outcome on ops findings.

NULL outcome = open. The ops monitor reads outcomes and notes on every run, so
a resolved finding recurring is a regression and a dismissed one isn't re-filed.
"""

from printer.tracking.migrations import Migration

migration = Migration(
    version=82,
    description="ops_findings operator outcome, note, and timestamp",
    sql="""\
ALTER TABLE ops_findings ADD COLUMN outcome TEXT;
ALTER TABLE ops_findings ADD COLUMN outcome_note TEXT;
ALTER TABLE ops_findings ADD COLUMN outcome_at TEXT;
""",
)

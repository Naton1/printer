"""Replace cycle_output with typed cycle_events table."""

from printer.tracking.migrations import Migration

migration = Migration(
    version=21,
    description="Replace cycle_output with typed cycle_events",
    sql="""\
CREATE TABLE IF NOT EXISTS cycle_events (
    run_id TEXT NOT NULL,
    seq INTEGER NOT NULL,
    event_type TEXT NOT NULL,
    block_seq INTEGER NOT NULL,
    timestamp TEXT NOT NULL,
    content TEXT NOT NULL DEFAULT '',
    tool_name TEXT,
    tool_call_id TEXT,
    PRIMARY KEY (run_id, seq)
);
CREATE INDEX IF NOT EXISTS idx_cycle_events_type ON cycle_events(run_id, event_type);
DROP TABLE IF EXISTS cycle_output;
""",
)

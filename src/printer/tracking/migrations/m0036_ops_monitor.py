"""Ops monitor tables — system-level behavior analysis runs and findings."""

from printer.tracking.migrations import Migration

migration = Migration(
    version=36,
    description="Add ops_runs and ops_findings tables for ops monitor",
    sql="""\
CREATE TABLE IF NOT EXISTS ops_runs (
    id TEXT PRIMARY KEY,
    status TEXT NOT NULL,
    started_at TEXT NOT NULL,
    ended_at TEXT,
    duration_ms INTEGER,
    assessment TEXT,
    error TEXT,
    prompt TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_ops_runs_created ON ops_runs(created_at DESC);

CREATE TABLE IF NOT EXISTS ops_findings (
    id TEXT PRIMARY KEY,
    ops_run_id TEXT NOT NULL REFERENCES ops_runs(id),
    severity TEXT NOT NULL,
    category TEXT NOT NULL,
    session_id TEXT,
    strategy_name TEXT,
    finding TEXT NOT NULL,
    recommendation TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_ops_findings_created ON ops_findings(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_ops_findings_run ON ops_findings(ops_run_id);
""",
)

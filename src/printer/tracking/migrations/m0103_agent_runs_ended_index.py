"""Index agent_runs.ended_at for the sandbox denial scan, which reads the runs ended in
its last five minutes every five minutes; without it each scan reads the whole table."""

from printer.tracking.migrations import Migration

migration = Migration(
    version=103,
    description="agent_runs.ended_at index",
    sql="CREATE INDEX IF NOT EXISTS idx_agent_runs_ended ON agent_runs(ended_at);\n",
)

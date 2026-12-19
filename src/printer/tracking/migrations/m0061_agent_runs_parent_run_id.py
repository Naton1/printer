"""Link child agent runs to their parent.

Adds a nullable ``parent_run_id`` FK on ``agent_runs`` so child runs (an
advisor invoked by a watcher check, a screening pass before a deep dream,
etc.) can be looked up from the parent. The index supports the dashboard's
"latest child of this parent" query.
"""

from printer.tracking.migrations import Migration

migration = Migration(
    version=61,
    description="Add agent_runs.parent_run_id for child-run linkage",
    sql="""\
ALTER TABLE agent_runs ADD COLUMN parent_run_id TEXT;
CREATE INDEX IF NOT EXISTS idx_agent_runs_parent
    ON agent_runs(parent_run_id, agent_type, started_at DESC);
""",
)

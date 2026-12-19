"""agent_runs.build_sha — the deployed build that ran each agent.

Lets a past run be re-rendered and replayed against the exact code that
produced it. Rows written before this column stay NULL.
"""

from printer.tracking.migrations import Migration

migration = Migration(
    version=87,
    description="agent_runs.build_sha",
    sql="ALTER TABLE agent_runs ADD COLUMN build_sha TEXT;\n",
)

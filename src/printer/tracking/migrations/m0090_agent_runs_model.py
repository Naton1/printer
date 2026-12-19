"""agent_runs.harness / model / effort — what each run was started with.

A replay compares arms by the model they ran. Main-agent runs are backfilled
from their cycle rows (effort only where the config snapshot recorded it);
role runs from before these columns stay NULL, since their models resolved from
settings at the time and weren't stored.
"""

from printer.tracking.migrations import Migration

migration = Migration(
    version=90,
    description="agent_runs.harness, model, effort",
    sql="""\
ALTER TABLE agent_runs ADD COLUMN harness TEXT;
ALTER TABLE agent_runs ADD COLUMN model TEXT;
ALTER TABLE agent_runs ADD COLUMN effort TEXT;
UPDATE agent_runs SET
    harness = c.harness,
    model = c.model,
    effort = CASE WHEN json_valid(c.config_snapshot)
                  THEN json_extract(c.config_snapshot, '$.effort') END
FROM cycles c
WHERE c.id = agent_runs.id;
""",
)

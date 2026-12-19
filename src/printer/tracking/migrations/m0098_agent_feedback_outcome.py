"""Operator outcome on agent feedback, with untriaged old rows closed.

NULL outcome = open. Only issues, missing capabilities and suggestions wait in
the open queue; observations are informational. Rows filed before 2026-09-20
predate the first triage and are closed as never triaged.
"""

from printer.tracking.migrations import Migration

migration = Migration(
    version=98,
    description="agent_feedback operator outcome, with untriaged old rows closed",
    sql=(
        "ALTER TABLE agent_feedback ADD COLUMN outcome TEXT;\n"
        "ALTER TABLE agent_feedback ADD COLUMN outcome_note TEXT;\n"
        "ALTER TABLE agent_feedback ADD COLUMN outcome_at TEXT;\n"
        "UPDATE agent_feedback SET outcome = 'dismissed', "
        "outcome_note = 'not triaged: filed before feedback outcomes existed', "
        "outcome_at = strftime('%Y-%m-%dT%H:%M:%f', 'now') || '000+00:00' "
        "WHERE outcome IS NULL AND created_at < '2026-09-20';\n"
    ),
)

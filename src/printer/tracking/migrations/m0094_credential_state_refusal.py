"""credential_state.refused_since / refusal_error — the open refusal, if any.

A refused account used to ride the cap ladder unpersisted, so every restart showed it
as available again until runs re-learned the refusal. ``refused_since`` is the start of
the current refusal episode (NULL while the account is accepted); ``refusal_error`` is
the provider's text, shown to the operator. No backfill — a past refusal can't be
inferred from the cap streak.
"""

from printer.tracking.migrations import Migration

migration = Migration(
    version=94,
    description="credential_state.refused_since and refusal_error",
    sql=(
        "ALTER TABLE credential_state ADD COLUMN refused_since TEXT;\n"
        "ALTER TABLE credential_state ADD COLUMN refusal_error TEXT;\n"
    ),
)

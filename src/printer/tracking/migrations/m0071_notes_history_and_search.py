"""Notes history + full-text history search index.

``notes_history`` closes the one destructive write path in the agent memory
system: ``save_note`` overwrites in place and ``delete_note`` hard-deletes, so
a superseded thesis was gone except as forensic residue in ``tool_calls``.
From now on the store archives the prior version on every overwrite/delete.

``history_search`` is a standalone FTS5 table indexing the agent's own past —
notes (current + archived versions), cycle reports (summary + next-cycle
plan), running-memory revisions, and review findings — so the ``search_history``
tool can answer "what was my thesis on X in May?" without knowing which cycle
to look in. Standalone (not external-content, no triggers) keeps all index
maintenance in explicit store-layer writes at the cost of duplicating the
indexed text; ``session_id``/``source``/``ref``/``created_at`` ride along
unindexed for filtering and provenance. Because those columns are unindexed,
``history_search_ref`` maps each replaceable document's identity to its FTS
rowid so write-path replaces and deletes are index seeks, not scans of the
whole content table; append-only archived note versions carry no ref row.
Note rows index the key alongside the content — keys carry agent-authored
labels (tickers, thesis names) worth matching. Review rows index the
assessment and learning insights only — learning ``evidence`` is audit-only
and never shown to the agent.

Scripted-strategy state notes (keys prefixed ``__script:``) are machine JSON
rewritten every cycle; they are excluded from the index here and from
archiving in the store. The ``substr`` comparison avoids ``LIKE``'s ``_``
wildcard.

Backfill volume is dominated by running-memory revisions (a full ~10 kB
document per cycle), so the first boot on a large database spends a few
seconds here and the file grows accordingly — accepted, one-time.

Rolling back past this deploy leaves both tables inert but intact. Writes made
during a rollback window are never indexed retroactively (this migration will
not re-run), and note overwrites during that window are not archived — a
permanent, bounded gap.
"""

from printer.tracking.migrations import Migration

migration = Migration(
    version=71,
    description="Add notes_history and the history_search FTS5 index with backfill",
    sql="""\
CREATE TABLE notes_history (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    key TEXT NOT NULL,
    content TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    superseded_at TEXT NOT NULL,
    reason TEXT NOT NULL
);

CREATE INDEX idx_notes_history_session_key
    ON notes_history(session_id, key, superseded_at DESC);

CREATE VIRTUAL TABLE history_search USING fts5(
    content,
    session_id UNINDEXED,
    source UNINDEXED,
    ref UNINDEXED,
    created_at UNINDEXED,
    tokenize = 'porter unicode61'
);

CREATE TABLE history_search_ref (
    session_id TEXT NOT NULL,
    source TEXT NOT NULL,
    ref TEXT NOT NULL,
    fts_rowid INTEGER NOT NULL,
    PRIMARY KEY (session_id, source, ref)
);

INSERT INTO history_search (content, session_id, source, ref, created_at)
SELECT key || char(10) || content, session_id, 'note', key, updated_at
FROM notes
WHERE substr(key, 1, 9) != '__script:' AND content != '';

INSERT INTO history_search (content, session_id, source, ref, created_at)
SELECT content, session_id, 'cycle_report', ref, created_at FROM (
    SELECT trim(coalesce(json_extract(c.structured_output, '$.summary'), '')
                || char(10) || char(10)
                || coalesce(json_extract(c.structured_output, '$.next_cycle_plan'), ''),
                ' ' || char(10)) AS content,
           ar.session_id AS session_id,
           c.id AS ref,
           coalesce(ar.started_at, ar.created_at) AS created_at
    FROM cycles c
    JOIN agent_runs ar ON ar.id = c.id
    WHERE coalesce(ar.session_id, '') != ''
      AND c.structured_output IS NOT NULL
      AND json_valid(c.structured_output)
)
WHERE content != '';

INSERT INTO history_search (content, session_id, source, ref, created_at)
SELECT rmh.content, ar.session_id, 'running_memory', rmh.id,
       coalesce(ar.started_at, ar.created_at)
FROM running_memory_history rmh
JOIN agent_runs ar ON ar.id = rmh.id
WHERE coalesce(ar.session_id, '') != '' AND rmh.content != '';

INSERT INTO history_search (content, session_id, source, ref, created_at)
SELECT content, session_id, 'review', ref, created_at FROM (
    SELECT trim(coalesce(d.assessment, '') || char(10)
                || CASE WHEN json_valid(d.learnings_json)
                        THEN coalesce(
                            (SELECT group_concat(json_extract(value, '$.insight'), char(10))
                             FROM json_each(d.learnings_json)), '')
                        ELSE '' END,
                ' ' || char(10)) AS content,
           ar.session_id AS session_id,
           d.id AS ref,
           coalesce(ar.started_at, ar.created_at) AS created_at
    FROM dreams d
    JOIN agent_runs ar ON ar.id = d.id
    WHERE coalesce(ar.session_id, '') != ''
)
WHERE content != '';

INSERT INTO history_search_ref (session_id, source, ref, fts_rowid)
SELECT session_id, source, ref, rowid FROM history_search
WHERE source != 'note_history';
""",
)

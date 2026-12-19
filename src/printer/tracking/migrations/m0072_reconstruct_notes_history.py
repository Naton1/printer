"""Reconstruct historical note versions from the tool-call audit log.

``notes_history`` (m0071) only captures overwrites/deletes from now on, but
the long-run value of note history lives in sessions that already have months
of churn behind them. Every past ``save_note`` payload survives in full in
``tool_calls.args_json`` (the audit decorator stores kwargs untruncated), so
the superseded versions are recoverable: per (session, key), each save that a
later save or delete superseded becomes an archive row, with ``superseded_at``
taken from the superseding call and ``reason`` from its kind. The final
surviving version of a still-live key is excluded — it is the current row in
``notes``. No-op re-saves (identical content) are skipped, matching what the
live archiving path would have recorded. Reconstructed rows are mirrored into
``history_search`` as ``note_history``; at this point the table holds only
reconstructed rows, so the mirror can read it wholesale.

Session attribution joins ``agent_runs`` via ``run_id`` with a ``cycle_id``
fallback (for agent cycles the run id is the cycle id). Rows resolving to no
session — orphans, or sessions since deleted — are skipped, as are scripted
``__script:`` state keys. Deletes count only when the result recorded
``status='deleted'`` (a ``not_found`` delete superseded nothing); a historical
delete whose result predates that JSON shape is skipped, in which case the
prior save is archived by the next save as an overwrite instead — content
preserved, reason approximate.

Best-effort provenance, not ground truth: timestamps are tool-call times, and
anything that predates audit logging is unrecoverable. Scans ``tool_calls``
twice via the ``tool_name`` index — seconds, one-time. Rollback: reconstructed
rows are plain data in tables the old code never reads; inert.
"""

from printer.tracking.migrations import Migration

migration = Migration(
    version=72,
    description="Backfill notes_history from tool_calls save_note/delete_note audit rows",
    sql="""\
INSERT INTO notes_history (id, session_id, key, content, updated_at, superseded_at, reason)
SELECT lower(hex(randomblob(6))), session_id, key, content, ts, next_ts,
       CASE next_kind WHEN 'delete' THEN 'delete' ELSE 'overwrite' END
FROM (
    SELECT e.session_id, e.key, e.content, e.ts, e.kind,
           LEAD(e.ts) OVER w AS next_ts,
           LEAD(e.kind) OVER w AS next_kind,
           LEAD(e.content) OVER w AS next_content
    FROM (
        SELECT coalesce(nullif(arr.session_id, ''), nullif(arc.session_id, '')) AS session_id,
               json_extract(tc.args_json, '$.key') AS key,
               json_extract(tc.args_json, '$.content') AS content,
               tc.timestamp AS ts,
               'save' AS kind
        FROM tool_calls tc
        LEFT JOIN agent_runs arr ON arr.id = tc.run_id
        LEFT JOIN agent_runs arc ON arc.id = tc.cycle_id
        WHERE tc.tool_name = 'save_note' AND tc.error IS NULL
          AND json_valid(tc.args_json)
          AND json_extract(tc.args_json, '$.key') IS NOT NULL
          AND json_extract(tc.args_json, '$.content') IS NOT NULL
        UNION ALL
        SELECT coalesce(nullif(arr.session_id, ''), nullif(arc.session_id, '')),
               json_extract(tc.args_json, '$.key'),
               NULL,
               tc.timestamp,
               'delete'
        FROM tool_calls tc
        LEFT JOIN agent_runs arr ON arr.id = tc.run_id
        LEFT JOIN agent_runs arc ON arc.id = tc.cycle_id
        WHERE tc.tool_name = 'delete_note' AND tc.error IS NULL
          AND json_valid(tc.args_json)
          AND json_extract(tc.args_json, '$.key') IS NOT NULL
          AND json_valid(tc.result_text)
          AND json_extract(tc.result_text, '$.status') = 'deleted'
    ) e
    WHERE e.session_id IS NOT NULL
      AND substr(e.key, 1, 9) != '__script:'
    WINDOW w AS (PARTITION BY e.session_id, e.key ORDER BY e.ts)
)
WHERE kind = 'save' AND next_ts IS NOT NULL
  AND NOT (next_kind = 'save' AND next_content = content);

INSERT INTO history_search (content, session_id, source, ref, created_at)
SELECT key || char(10) || content, session_id, 'note_history', key, updated_at
FROM notes_history;
""",
)

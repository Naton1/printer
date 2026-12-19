"""Search mixin — history_search FTS index maintenance and queries.

The ``history_search`` FTS5 table is a standalone copy of searchable text from
notes (current + archived), cycle reports, running-memory revisions, and
review findings. Write sites in the other mixins keep it in sync through the
``_history_index_*`` helpers here — there are no triggers.

``history_search_ref`` maps each replaceable document's identity
``(session_id, source, ref)`` to its FTS rowid so replaces and deletes are
index seeks rather than scans of the whole FTS content table (its filter
columns are UNINDEXED). Append-only rows (archived note versions) carry no
ref row — they are only ever deleted by the session cascade.
"""

from printer.tracking._base import TrackingStoreBase
from printer.tracking._helpers import _cycle_number_map, _in_clause
from printer.tracking.models import HistorySearch, HistorySearchHit, HistorySource

_SNIPPET_TOKENS = 32

# One FTS pass computes collapse groups, per-source totals, and recency ranks
# over cheap rows; snippets are computed in a second pass for surviving rows
# only. snippet() cannot share a SELECT with window functions, and computing it
# here would pay tokenization for every match, including the collapsed-away
# majority. Versioned sources collapse per document (running memory is one
# document; notes group per key); cycle reports and reviews have unique refs,
# so they pass through as individual hits.
_MATCH_SQL = f"""\
SELECT rowid, source, ref, created_at, match_count, earliest, source_total FROM (
    SELECT rowid, source, ref, created_at,
           ROW_NUMBER() OVER (PARTITION BY source, grp ORDER BY created_at DESC) AS rn,
           COUNT(*) OVER (PARTITION BY source, grp) AS match_count,
           MIN(created_at) OVER (PARTITION BY source, grp) AS earliest,
           COUNT(*) OVER (PARTITION BY source) AS source_total
    FROM (
        SELECT rowid, source, ref, created_at,
               CASE WHEN source = '{HistorySource.RUNNING_MEMORY}' THEN '' ELSE ref END AS grp
        FROM history_search
        WHERE history_search MATCH ? AND session_id = ?
    )
) WHERE rn = 1
ORDER BY created_at DESC
"""


def fts_match_query(raw: str, *, any_term: bool = False) -> str | None:
    """Build a safe FTS5 MATCH expression from free text.

    Every whitespace token is stripped of quote characters, kept only if it
    contains an alphanumeric, then double-quoted; tokens are joined with
    implicit AND (or OR when *any_term*). Quoting neutralizes all MATCH
    operators, so agent-supplied text can never produce a syntax error.
    Returns None when nothing searchable remains.
    """
    tokens: list[str] = []
    for tok in raw.split():
        cleaned = tok.replace('"', "")
        if any(c.isalnum() for c in cleaned):
            tokens.append(f'"{cleaned}"')
    return (" OR " if any_term else " ").join(tokens) or None


class SearchMixin(TrackingStoreBase):
    """history_search index writes and the collapse-aware search query."""

    async def _history_index_replace(
        self, *, session_id: str, source: HistorySource, ref: str, content: str, created_at: str
    ) -> None:
        """Replace the index row for (session, source, ref); empty content deletes."""
        async with self._transaction():
            cursor = await self._conn.execute(
                "SELECT fts_rowid FROM history_search_ref "
                "WHERE session_id = ? AND source = ? AND ref = ?",
                (session_id, source, ref),
            )
            existing = await cursor.fetchone()
            if existing is not None:
                await self._conn.execute(
                    "DELETE FROM history_search WHERE rowid = ?", (existing["fts_rowid"],)
                )
            if not content:
                if existing is not None:
                    await self._conn.execute(
                        "DELETE FROM history_search_ref "
                        "WHERE session_id = ? AND source = ? AND ref = ?",
                        (session_id, source, ref),
                    )
                return
            cursor = await self._conn.execute(
                "INSERT INTO history_search (content, session_id, source, ref, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (content, session_id, source, ref, created_at),
            )
            await self._conn.execute(
                "INSERT INTO history_search_ref (session_id, source, ref, fts_rowid) "
                "VALUES (?, ?, ?, ?) "
                "ON CONFLICT(session_id, source, ref) DO UPDATE SET fts_rowid = excluded.fts_rowid",
                (session_id, source, ref, cursor.lastrowid),
            )

    async def _history_index_append(
        self, *, session_id: str, source: HistorySource, ref: str, content: str, created_at: str
    ) -> None:
        """Append an index row for append-only sources (archived note versions)."""
        await self._write(
            "INSERT INTO history_search (content, session_id, source, ref, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (content, session_id, source, ref, created_at),
        )

    async def _history_index_delete(
        self, *, session_id: str, source: HistorySource, ref: str
    ) -> None:
        await self._history_index_replace(
            session_id=session_id, source=source, ref=ref, content="", created_at=""
        )

    async def _history_index_from_run(
        self, *, source: HistorySource, run_id: str, content: str
    ) -> None:
        """Replace the index row for an agent run, attributing session and time
        from its ``agent_runs`` header. Session-less runs index nothing."""
        async with self._transaction():
            cursor = await self._conn.execute(
                "SELECT session_id, coalesce(started_at, created_at) AS created_at "
                "FROM agent_runs WHERE id = ?",
                (run_id,),
            )
            run = await cursor.fetchone()
            if run is None or not run["session_id"]:
                return
            await self._history_index_replace(
                session_id=run["session_id"],
                source=source,
                ref=run_id,
                content=content,
                created_at=run["created_at"],
            )

    async def search_history(
        self,
        session_id: str,
        match_query: str,
        *,
        limit_per_source: int = 3,
    ) -> HistorySearch:
        """Search the session's history index with a ``fts_match_query`` expression.

        Near-duplicate documents collapse to their latest matching version —
        archived note versions per key, running-memory revisions as one group —
        with a match count and date range; cycle reports and reviews return
        individually. All sources are newest-first, capped at
        *limit_per_source*.
        """
        cursor = await self._conn.execute(_MATCH_SQL, (match_query, session_id))
        rows = await cursor.fetchall()

        hits: list[HistorySearchHit] = []
        rowids: list[int] = []
        totals: dict[str, int] = {}
        per_source: dict[str, int] = {}
        for row in rows:
            totals[row["source"]] = row["source_total"]
            shown = per_source.get(row["source"], 0)
            if shown >= limit_per_source:
                continue
            per_source[row["source"]] = shown + 1
            rowids.append(row["rowid"])
            hits.append(
                HistorySearchHit(
                    source=row["source"],
                    ref=row["ref"],
                    snippet="",
                    created_at=row["created_at"],
                    match_count=row["match_count"],
                    earliest_match=row["earliest"] if row["match_count"] > 1 else None,
                    cycle_number=None,
                )
            )

        if hits:
            ph = ", ".join("?" for _ in rowids)
            cursor = await self._conn.execute(
                f"SELECT rowid, snippet(history_search, 0, '>>', '<<', ' … ', "
                f"{_SNIPPET_TOKENS}) AS snip "
                f"FROM history_search WHERE history_search MATCH ? AND rowid IN ({ph})",
                (match_query, *rowids),
            )
            snippets = {row["rowid"]: row["snip"] for row in await cursor.fetchall()}
            for hit, rowid in zip(hits, rowids, strict=True):
                hit["snippet"] = snippets.get(rowid, "")

        await self._resolve_cycle_numbers(session_id, hits)
        return HistorySearch(hits=hits, total_by_source=totals)

    async def _resolve_cycle_numbers(self, session_id: str, hits: list[HistorySearchHit]) -> None:
        """Fill ``cycle_number`` in place: cycle-report refs are cycle ids,
        review refs resolve via their run header, running-memory rows carry
        their cycle number directly."""
        rmh_refs = [h["ref"] for h in hits if h["source"] == HistorySource.RUNNING_MEMORY]
        if rmh_refs:
            ph, ids = _in_clause(rmh_refs)
            cursor = await self._conn.execute(
                f"SELECT id, cycle_number FROM running_memory_history WHERE id IN ({ph})", ids
            )
            rmh_numbers = {row["id"]: row["cycle_number"] for row in await cursor.fetchall()}
            for hit in hits:
                if hit["source"] == HistorySource.RUNNING_MEMORY:
                    hit["cycle_number"] = rmh_numbers.get(hit["ref"])

        review_cycle: dict[str, str] = {}
        review_refs = [h["ref"] for h in hits if h["source"] == HistorySource.REVIEW]
        if review_refs:
            ph, ids = _in_clause(review_refs)
            cursor = await self._conn.execute(
                f"SELECT id, cycle_id FROM agent_runs WHERE id IN ({ph})", ids
            )
            review_cycle = {
                row["id"]: row["cycle_id"] for row in await cursor.fetchall() if row["cycle_id"]
            }

        cycle_ids = {h["ref"] for h in hits if h["source"] == HistorySource.CYCLE_REPORT}
        cycle_ids.update(review_cycle.values())
        if not cycle_ids:
            return
        numbers = await _cycle_number_map(self._conn, session_id, cycle_ids)
        for hit in hits:
            if hit["source"] == HistorySource.CYCLE_REPORT:
                hit["cycle_number"] = numbers.get(hit["ref"])
            elif hit["source"] == HistorySource.REVIEW:
                cycle_id = review_cycle.get(hit["ref"])
                hit["cycle_number"] = numbers.get(cycle_id) if cycle_id else None

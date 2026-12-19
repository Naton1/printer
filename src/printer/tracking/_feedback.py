"""Feedback mixin — agent feedback records and their operator outcomes."""

from printer.support.utils import generate_id
from printer.tracking._base import TrackingStoreBase
from printer.tracking._converters import row_to_agent_feedback
from printer.tracking._helpers import _in_clause, _now_iso, outcome_columns
from printer.tracking.models import (
    FEEDBACK_QUEUE_CATEGORIES,
    AgentFeedback,
    OperatorOutcome,
    OutcomeCounts,
)

# Open: waiting in the queue for an operator outcome.
_QUEUED_PLACEHOLDERS, _QUEUED = _in_clause(FEEDBACK_QUEUE_CATEGORIES)
_OPEN = f"(outcome IS NULL AND category IN ({_QUEUED_PLACEHOLDERS}))"


class FeedbackMixin(TrackingStoreBase):
    """Agent feedback submission and retrieval."""

    async def add_feedback(
        self,
        session_id: str,
        cycle_id: str | None,
        strategy_name: str,
        category: str,
        message: str,
    ) -> str:
        """Persist agent feedback. Returns the feedback ID."""
        fb_id = generate_id()
        now = _now_iso()
        await self._write(
            "INSERT INTO agent_feedback "
            "(id, session_id, cycle_id, strategy_name, category, message, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (fb_id, session_id, cycle_id, strategy_name, category, message, now),
        )
        self._log.info(
            "agent_feedback_added",
            session_id=session_id,
            feedback_id=fb_id,
            category=category,
        )
        return fb_id

    async def get_feedback(
        self, session_id: str, *, limit: int = 50, offset: int = 0
    ) -> list[AgentFeedback]:
        """Get agent feedback for a session, newest first."""
        cursor = await self._conn.execute(
            "SELECT * FROM agent_feedback WHERE session_id = ? "
            "ORDER BY created_at DESC LIMIT ? OFFSET ?",
            (session_id, limit, offset),
        )
        rows = await cursor.fetchall()
        return [row_to_agent_feedback(r) for r in rows]

    async def count_feedback(self, session_id: str) -> int:
        """Count agent feedback for a session (for pagination)."""
        return await self._count(
            "SELECT COUNT(*) FROM agent_feedback WHERE session_id = ?",
            (session_id,),
        )

    async def get_all_feedback(
        self,
        *,
        category: str | None = None,
        strategy_name: str | None = None,
        open_only: bool = False,
        limit: int = 50,
        offset: int = 0,
    ) -> list[AgentFeedback]:
        """Get feedback across all sessions, newest first.

        ``open_only`` keeps the open queue: issues, missing capabilities and
        suggestions with no outcome yet.
        """
        where, params = _all_feedback_filter(category, strategy_name, open_only=open_only)
        params.extend([limit, offset])
        cursor = await self._conn.execute(
            f"SELECT * FROM agent_feedback{where} ORDER BY created_at DESC LIMIT ? OFFSET ?",
            params,
        )
        rows = await cursor.fetchall()
        return [row_to_agent_feedback(r) for r in rows]

    async def count_all_feedback(self) -> OutcomeCounts:
        """Feedback across all sessions and how much of it is open, in one query."""
        cursor = await self._conn.execute(
            f"SELECT COUNT(*), COALESCE(SUM({_OPEN}), 0) FROM agent_feedback", _QUEUED
        )
        row = await cursor.fetchone()
        return OutcomeCounts(total=row[0], open=row[1]) if row else OutcomeCounts(0, 0)

    async def get_feedback_by_id(self, feedback_id: str) -> AgentFeedback | None:
        """Get a single feedback item by ID (supports prefix match)."""
        row = await self._row_by_id_prefix("agent_feedback", feedback_id)
        return row_to_agent_feedback(row) if row else None

    async def set_feedback_outcome(
        self,
        feedback_id: str,
        outcome: OperatorOutcome | None,
        *,
        note: str | None = None,
    ) -> AgentFeedback | None:
        """Record the operator's verdict on a feedback item; ``None`` reopens it.

        Accepts an ID prefix. Returns the updated item, or None when it doesn't
        exist (or the prefix is ambiguous).
        """
        existing = await self.get_feedback_by_id(feedback_id)
        if existing is None:
            return None
        await self._write(
            "UPDATE agent_feedback SET outcome = ?, outcome_note = ?, outcome_at = ? WHERE id = ?",
            (*outcome_columns(outcome, note), existing.id),
        )
        self._log.info(
            "agent_feedback_outcome_set",
            feedback_id=existing.id,
            outcome=outcome.value if outcome is not None else "open",
        )
        return await self.get_feedback_by_id(existing.id)


def _all_feedback_filter(
    category: str | None, strategy_name: str | None, *, open_only: bool
) -> tuple[str, list[object]]:
    """WHERE clause (empty, or with a leading space) and params for cross-session reads."""
    conditions: list[str] = []
    params: list[object] = []
    if category is not None:
        conditions.append("category = ?")
        params.append(category)
    if strategy_name is not None:
        conditions.append("strategy_name = ?")
        params.append(strategy_name)
    if open_only:
        conditions.append(_OPEN)
        params.extend(_QUEUED)
    return (" WHERE " + " AND ".join(conditions) if conditions else ""), params

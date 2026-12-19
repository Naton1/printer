"""Messages mixin — operator-to-agent messages."""

from printer.support.utils import generate_id
from printer.tracking._base import TrackingStoreBase
from printer.tracking._converters import row_to_operator_message
from printer.tracking._helpers import _in_clause, _now_iso
from printer.tracking.models import MessageSource, OperatorMessage


class MessagesMixin(TrackingStoreBase):
    """Operator message delivery and acknowledgment."""

    async def add_operator_message(
        self, session_id: str, message: str, *, source: MessageSource = MessageSource.OPERATOR
    ) -> str:
        """Add a message for the agent. Returns the message ID."""
        msg_id = generate_id()
        now = _now_iso()
        await self._write(
            "INSERT INTO operator_messages (id, session_id, message, created_at, source) "
            "VALUES (?, ?, ?, ?, ?)",
            (msg_id, session_id, message, now, source.value),
        )
        self._log.info(
            "operator_message_added", session_id=session_id, message_id=msg_id, source=source.value
        )
        return msg_id

    async def add_system_notice(self, session_id: str, message: str) -> str:
        """Queue a system-authored notice for the agent's next cycle prompt."""
        return await self.add_operator_message(session_id, message, source=MessageSource.SYSTEM)

    async def get_operator_messages(
        self, session_id: str, *, limit: int = 50, offset: int = 0
    ) -> list[OperatorMessage]:
        """Get operator messages for a session, newest first."""
        cursor = await self._conn.execute(
            "SELECT * FROM operator_messages WHERE session_id = ? "
            "ORDER BY created_at DESC LIMIT ? OFFSET ?",
            (session_id, limit, offset),
        )
        rows = await cursor.fetchall()
        return [row_to_operator_message(r) for r in rows]

    async def count_operator_messages(self, session_id: str) -> int:
        """Count operator messages for a session (for pagination)."""
        return await self._count(
            "SELECT COUNT(*) FROM operator_messages WHERE session_id = ?",
            (session_id,),
        )

    async def get_unacknowledged_messages(self, session_id: str) -> list[OperatorMessage]:
        """Get unacknowledged operator messages, oldest first (for prompt injection)."""
        cursor = await self._conn.execute(
            "SELECT * FROM operator_messages "
            "WHERE session_id = ? AND acknowledged_cycle_id IS NULL "
            "ORDER BY created_at ASC",
            (session_id,),
        )
        rows = await cursor.fetchall()
        return [row_to_operator_message(r) for r in rows]

    async def acknowledge_messages(
        self, session_id: str, cycle_id: str, message_ids: list[str]
    ) -> int:
        """Mark specific messages as acknowledged by a cycle. Returns count."""
        if not message_ids:
            return 0
        ph, ids = _in_clause(message_ids)
        cursor = await self._write(
            f"UPDATE operator_messages SET acknowledged_cycle_id = ? "
            f"WHERE session_id = ? AND id IN ({ph})",
            (cycle_id, session_id, *ids),
        )
        return cursor.rowcount

    async def get_messages_for_cycle(self, session_id: str, cycle_id: str) -> list[OperatorMessage]:
        """Get operator messages that were acknowledged by a specific cycle.

        Used by the light dreamer to see what operator directives the agent
        received this cycle, so it can incorporate them into running memory.
        """
        cursor = await self._conn.execute(
            "SELECT * FROM operator_messages "
            "WHERE session_id = ? AND acknowledged_cycle_id = ? "
            "ORDER BY created_at ASC",
            (session_id, cycle_id),
        )
        rows = await cursor.fetchall()
        return [row_to_operator_message(r) for r in rows]

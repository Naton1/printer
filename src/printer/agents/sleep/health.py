"""Health tracking for a session's sleep agents."""

from collections import Counter

from printer.support.alerts import AlertEvent, AlertManager

# Consecutive failures of one sleep-agent role before it counts as degraded.
_SLEEP_AGENT_ALERT_FAILURES = 3


class SleepAgentHealth:
    """Consecutive-failure tracker for a session's sleep agents.

    A single dreamer/light-dream failure is benign (logged and skipped), but a
    persistently broken pipeline silently stops running-memory and review
    updates. Alert once a role fails several sleeps in a row; the
    per-(event, session) cooldown keeps repeats to one per window.
    """

    def __init__(self, alerts: AlertManager, *, session_id: str, strategy: str) -> None:
        self._alerts = alerts
        self._session_id = session_id
        self._strategy = strategy
        self._failures: Counter[str] = Counter()

    def record(self, role: str, *, ok: bool, error: str = "") -> None:
        """Record one sleep-agent outcome; alert at the consecutive threshold."""
        if ok:
            self._failures[role] = 0
            return
        self._failures[role] += 1
        count = self._failures[role]
        if count >= _SLEEP_AGENT_ALERT_FAILURES:
            self._alerts.send_nowait(
                AlertEvent.SLEEP_AGENT_DEGRADED,
                "Sleep Agent Degraded",
                (
                    f"Strategy: {self._strategy}\nRole: {role}\n"
                    f"{count} consecutive failures\nLatest: {error or 'unknown'}"
                ),
                severity="warning",
                session_id=self._session_id,
                strategy=self._strategy,
            )

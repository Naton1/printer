"""A deterministic session the role user-prompt goldens gather from.

Every row is written under a clock that ticks a minute per read, so timestamps,
and the ages the prompts render from them, are the same on every run.
"""

import json
from datetime import timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from printer.tracking.models import AgentRunStatus
from printer.tracking.store import TrackingStore
from tests.cycle_fixtures import NOW, SESSION_ID
from tests.helpers import (
    complete_seeded_dream,
    seed_dream,
    seed_light_dream_entry,
    seed_report_cycle,
    ticking_datetime,
)

STRATEGY = "example-stock-trader"
# Where the seeded history starts; the gathers run at NOW.
_HISTORY_START = NOW - timedelta(days=3)

_REPORTS = [
    ("Bought 20 NVDA at 104.10 on the gap fill.", "Hold NVDA; add below 101."),
    ("Held NVDA through CPI; no new entries.", "Watch the 101 level."),
    ("Trimmed 5 NVDA at 109.80 into strength.", "Let the rest run; stop at 103."),
    ("Opened 10 MSFT at 431.20 after the earnings drift.", "Size MSFT up if 425 holds."),
    ("Held both; volume thin ahead of FOMC.", "Stay flat on new risk until the Fed."),
    ("Added 5 MSFT at 427.40 on the Fed dip.", "Hold; review stops tomorrow."),
    ("Raised the NVDA stop to 106.", "Hold into the open."),
]
# The newest report's watcher.
_WATCHER = {
    "prompt": "Wake if NVDA trades below 106 or MSFT below 425.",
    "symbols": ["NVDA", "MSFT"],
    "baseline": "NVDA 108.20, MSFT 428.90",
}


async def build_role_session(path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """Seed the session and return its newest cycle's id.

    Seven report cycles with tool activity, two notes, running memory
    through cycle 4, and a finished review after cycle 3 whose findings still
    stand — so every role prompt renders each of its sections.
    """
    with monkeypatch.context() as m:
        m.setattr(
            "printer.tracking._helpers.datetime",
            ticking_datetime(_HISTORY_START, timedelta(minutes=1)),
        )
        async with await TrackingStore.create(db_path=path) as store:
            await store.create_session(SESSION_ID, STRATEGY, "claude_agent_sdk", "claude-opus-5-5")
            cycle_ids = [await _report_cycle(store, n, *r) for n, r in enumerate(_REPORTS, 1)]
            await store.save_note(
                SESSION_ID, "NVDA_THESIS", "Gap fills hold above 101; exit below 103."
            )
            await store.save_note(SESSION_ID, "RULES", "No new entries on FOMC day.")
            await seed_light_dream_entry(
                store,
                session_id=SESSION_ID,
                cycle_id=cycle_ids[3],
                cycle_number=4,
                content="NVDA gap fills held three times this month.",
            )
            review = await seed_dream(store, SESSION_ID, cycle_ids[2], reason="fills to grade")
            await complete_seeded_dream(
                store,
                review,
                status=AgentRunStatus.COMPLETED,
                duration_ms=600_000,
                assessment="Entries sized well; exits late.",
                learnings_json=json.dumps(
                    [
                        {
                            "insight": "Trim into strength before the close, not after.",
                            "evidence": "cycle 3",
                        }
                    ]
                ),
            )
            await store.log_portfolio_snapshot(
                cycle_ids[-1],
                equity=Decimal(25_000),
                buying_power=Decimal(9_400),
                total_pnl=Decimal(312),
                session_id=SESSION_ID,
                cash=Decimal(9_400),
            )
            return cycle_ids[-1]


async def _report_cycle(store: TrackingStore, number: int, summary: str, plan: str) -> str:
    cycle_id = await seed_report_cycle(
        store,
        SESSION_ID,
        summary=summary,
        plan=plan,
        watcher=_WATCHER if number == len(_REPORTS) else None,
    )
    await store.append_event(cycle_id, seq=0, event_type="thinking", content=f"Cycle {number}.")
    await store.append_event(cycle_id, seq=1, event_type="text", content=summary)
    await store.log_tool_call(cycle_id, "get_quote", '{"symbol": "NVDA"}', 40)
    return cycle_id

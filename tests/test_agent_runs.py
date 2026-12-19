"""Tests for the unified agent_runs table and RunsMixin."""

import html
import re
from collections.abc import Callable
from datetime import UTC, datetime
from decimal import Decimal
from typing import ClassVar

import pytest
import structlog.testing
from fastapi import FastAPI

from printer.support.types import AgentRole
from printer.tracking._runs import BudgetMetrics, TokenMetrics
from printer.tracking.models import AgentRunStatus, CycleStatus
from printer.tracking.store import TrackingStore
from tests.conftest import (
    dashboard_client as _client,
)
from tests.helpers import (
    EMPTY_TRIGGERS_JSON,
    complete_seeded_dream,
    record_agent_run,
    seed_dream,
    seed_dream_screen,
    seed_session,
    seed_watcher_check,
    status_badge_html,
)


async def _seed_cost(
    store: TrackingStore,
    run_id: str,
    cost: str,
    *,
    billed: bool | None,
    session_id: str | None = None,
    started_at: datetime = datetime(2026, 12, 14, 1, tzinfo=UTC),
) -> None:
    await record_agent_run(
        store,
        run_id=run_id,
        agent_type=AgentRole.DREAMER,
        session_id=session_id,
        cycle_id=None,
        started_at=started_at,
        ended_at=started_at,
        duration_ms=1,
        status=AgentRunStatus.COMPLETED.value,
        token_metrics=TokenMetrics(cost_usd=Decimal(cost), billed=billed),
    )


class TestAgentRunsBackfill:
    async def test_fresh_db_has_no_runs(self, tracking_store: TrackingStore) -> None:
        assert await tracking_store.count_agent_runs() == 0
        assert await tracking_store.list_agent_runs() == []


class TestCyclesWriteAgentRuns:
    async def test_create_cycle_writes_agent_runs_row(self, tracking_store: TrackingStore) -> None:
        session_id = await tracking_store.create_session(
            "sess-1", "noop", "claude_agent_sdk", "opus"
        )
        cycle_id = await tracking_store.create_cycle(
            harness="claude_agent_sdk",
            model="opus",
            agent_role=AgentRole.AGENT,
            prompt="hi",
            session_id=session_id,
        )
        run = await tracking_store.get_agent_run(cycle_id)
        assert run is not None
        assert run["agent_type"] == AgentRole.AGENT.value
        assert run["session_id"] == session_id
        assert run["cycle_id"] == cycle_id
        assert run["status"] == CycleStatus.RUNNING.value
        assert run["prompt"] == "hi"
        assert run["started_at"] is not None
        assert run["ended_at"] is None

    async def test_complete_cycle_updates_agent_runs(self, tracking_store: TrackingStore) -> None:
        cycle_id = await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT
        )
        await tracking_store.complete_cycle(cycle_id, CycleStatus.COMPLETED)
        run = await tracking_store.get_agent_run(cycle_id)
        assert run is not None
        assert run["status"] == CycleStatus.COMPLETED.value
        assert run["ended_at"] is not None
        assert run["duration_ms"] is not None
        assert run["duration_ms"] >= 0


class TestTokenMetricsPersistence:
    async def test_complete_cycle_round_trips_token_metrics(
        self, tracking_store: TrackingStore
    ) -> None:
        cycle_id = await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT
        )
        await tracking_store.complete_cycle(
            cycle_id,
            CycleStatus.COMPLETED,
            token_metrics=TokenMetrics(
                input_tokens=42,
                output_tokens=7,
                cache_read_input_tokens=100,
                cache_creation_input_tokens=50,
                peak_context_tokens=12000,
                cost_usd=Decimal("0.0432"),
            ),
        )
        run = await tracking_store.get_agent_run(cycle_id)
        assert run is not None
        assert run["input_tokens"] == 42
        assert run["output_tokens"] == 7
        assert run["cache_read_input_tokens"] == 100
        assert run["cache_creation_input_tokens"] == 50
        assert run["peak_context_tokens"] == 12000
        assert run["cost_usd"] == "0.0432"

    async def test_metrics_default_to_null(self, tracking_store: TrackingStore) -> None:
        """Callers that pass no token_metrics or budget leave the columns NULL."""
        cycle_id = await tracking_store.create_cycle(
            harness="scripted", model="rules", agent_role=AgentRole.AGENT
        )
        await tracking_store.complete_cycle(cycle_id, CycleStatus.COMPLETED)
        run = await tracking_store.get_agent_run(cycle_id)
        assert run is not None
        assert run["input_tokens"] is None
        assert run["output_tokens"] is None
        assert run["cost_usd"] is None
        assert run["peak_context_tokens"] is None
        assert run["budget_calls"] is None
        assert run["budget_exhausted"] is None

    def test_from_metadata_parses_strings(self) -> None:
        tm = TokenMetrics.from_metadata(
            {
                "input_tokens": "42",
                "output_tokens": "7",
                "cache_read_input_tokens": "100",
                "cache_creation_input_tokens": "50",
                "peak_context_tokens": "12000",
                "cost_usd": "0.0432",
            }
        )
        assert tm is not None
        assert tm.input_tokens == 42
        assert tm.output_tokens == 7
        assert tm.peak_context_tokens == 12000
        assert tm.cost_usd == Decimal("0.0432")

    def test_from_metadata_reads_the_billed_flag(self) -> None:
        billed = TokenMetrics.from_metadata({"cost_usd": "1.5", "billed": "true"})
        estimated = TokenMetrics.from_metadata({"cost_usd": "1.5"})
        assert billed is not None and billed.billed is True
        assert estimated is not None and estimated.billed is None

    def test_from_metadata_logs_a_malformed_value_and_keeps_the_rest(self) -> None:
        """Harnesses write these fields typed, so a bad one is a bug to surface; it
        mustn't fail the finished run whose usage is being recorded."""
        with structlog.testing.capture_logs() as logs:
            tm = TokenMetrics.from_metadata(
                {"input_tokens": "42", "output_tokens": "12.5", "cost_usd": "abc"}
            )

        assert tm == TokenMetrics(input_tokens=42)
        malformed = [(e["field"], e["value"], e["log_level"]) for e in logs]
        assert malformed == [("output_tokens", "12.5", "error"), ("cost_usd", "abc", "error")]

    def test_from_metadata_no_token_fields_returns_none(self) -> None:
        """Empty, missing, or token-free metadata all read as "no data" — an all-None
        TokenMetrics would let base-key-only failure metadata (model/duration) shadow
        a salvaged streamed-usage tally."""
        assert TokenMetrics.from_metadata({}) is None
        assert TokenMetrics.from_metadata(None) is None
        assert TokenMetrics.from_metadata({"model": "x", "duration_ms": "9"}) is None
        assert TokenMetrics.from_metadata({"input_tokens": "", "cost_usd": ""}) is None


class TestBudgetMetricsPersistence:
    async def test_update_agent_run_persists_ledger(self, tracking_store: TrackingStore) -> None:
        """The cycle path: one write at the cycle's exit, additive to completion."""
        cycle_id = await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT
        )
        await tracking_store.complete_cycle(cycle_id, CycleStatus.COMPLETED)
        await tracking_store.update_agent_run(
            cycle_id,
            budget=BudgetMetrics(
                calls=387,
                chars=775_632,
                call_limit=400,
                char_limit=1_000_000,
                delegate_call_limit=300,
                delegate_char_limit=750_000,
                refusals=2,
                exhausted=True,
            ),
        )
        run = await tracking_store.get_agent_run(cycle_id)
        assert run is not None
        assert run["budget_calls"] == 387
        assert run["budget_chars"] == 775_632
        assert run["budget_call_limit"] == 400
        assert run["budget_char_limit"] == 1_000_000
        assert run["budget_delegate_call_limit"] == 300
        assert run["budget_delegate_char_limit"] == 750_000
        assert run["budget_refusals"] == 2
        assert run["budget_exhausted"] is True

    async def test_handle_ledger_survives_a_failing_run(
        self, tracking_store: TrackingStore
    ) -> None:
        """The role-run path: the store's finally persists what the handle holds."""
        run_id = ""
        with pytest.raises(RuntimeError):
            async with tracking_store.agent_run(
                agent_type=AgentRole.DREAMER, session_id="s1", cycle_id=None
            ) as handle:
                run_id = handle.id
                handle.budget_metrics = BudgetMetrics(
                    calls=52,
                    chars=900_000,
                    call_limit=None,
                    char_limit=1_000_000,
                    delegate_call_limit=None,
                    delegate_char_limit=750_000,
                    refusals=3,
                    exhausted=True,
                )
                raise RuntimeError("boom")
        run = await tracking_store.get_agent_run(run_id)
        assert run is not None
        assert run["status"] == "failed"
        assert run["budget_chars"] == 900_000
        assert run["budget_refusals"] == 3
        assert run["budget_exhausted"] is True


class TestSessionCostTotals:
    async def test_aggregates_token_and_cost_across_runs(
        self, tracking_store: TrackingStore
    ) -> None:
        session_id = await tracking_store.create_session(
            "s-cost", "noop", "claude_agent_sdk", "opus"
        )
        for _ in range(3):
            cycle_id = await tracking_store.create_cycle(
                harness="claude_agent_sdk",
                model="opus",
                agent_role=AgentRole.AGENT,
                session_id=session_id,
            )
            await tracking_store.complete_cycle(
                cycle_id,
                CycleStatus.COMPLETED,
                token_metrics=TokenMetrics(
                    input_tokens=100,
                    output_tokens=50,
                    cost_usd=Decimal("0.05"),
                ),
            )

        totals = await tracking_store.session_cost_totals(session_id)

        assert totals["input_tokens"] == 300
        assert totals["output_tokens"] == 150
        assert totals["runs_with_metrics"] == 3
        assert totals["cost_usd"] == Decimal("0.15")

    async def test_excludes_runs_without_cost(self, tracking_store: TrackingStore) -> None:
        """Scripted / pre-migration runs (cost_usd NULL) don't count toward runs_with_metrics."""
        session_id = await tracking_store.create_session(
            "s-mixed", "noop", "claude_agent_sdk", "opus"
        )

        with_cost = await tracking_store.create_cycle(
            harness="claude_agent_sdk",
            model="opus",
            agent_role=AgentRole.AGENT,
            session_id=session_id,
        )
        await tracking_store.complete_cycle(
            with_cost,
            CycleStatus.COMPLETED,
            token_metrics=TokenMetrics(input_tokens=10, cost_usd=Decimal("0.01")),
        )

        without_cost = await tracking_store.create_cycle(
            harness="scripted",
            model="rules",
            agent_role=AgentRole.AGENT,
            session_id=session_id,
        )
        await tracking_store.complete_cycle(without_cost, CycleStatus.COMPLETED)

        totals = await tracking_store.session_cost_totals(session_id)

        assert totals["runs_with_metrics"] == 1
        assert totals["cost_usd"] == Decimal("0.01")
        assert totals["input_tokens"] == 10

    async def test_splits_out_the_billed_cost(self, tracking_store: TrackingStore) -> None:
        session_id = await tracking_store.create_session(
            "s-billed", "noop", "claude_agent_sdk", "opus"
        )
        await _seed_cost(tracking_store, "est", "0.10", billed=None, session_id=session_id)
        await _seed_cost(tracking_store, "b1", "0.25", billed=True, session_id=session_id)

        totals = await tracking_store.session_cost_totals(session_id)

        assert totals["cost_usd"] == Decimal("0.35")
        assert totals["billed_cost_usd"] == Decimal("0.25")

    async def test_billed_cost_since_counts_billed_runs_started_in_the_window(
        self, tracking_store: TrackingStore
    ) -> None:
        for run_id, started, cost, billed in (
            ("yesterday", datetime(2026, 12, 13, 23, 59, tzinfo=UTC), "5", True),
            ("today-est", datetime(2026, 12, 14, 0, 10, tzinfo=UTC), "7", None),
            ("today-1", datetime(2026, 12, 14, tzinfo=UTC), "1.25", True),
            ("today-2", datetime(2026, 12, 14, 9, 30, tzinfo=UTC), "2.50", True),
        ):
            await _seed_cost(tracking_store, run_id, cost, billed=billed, started_at=started)

        spent = await tracking_store.billed_cost_since(datetime(2026, 12, 14, tzinfo=UTC))

        assert spent == Decimal("3.75")

    async def test_empty_session_returns_zeros(self, tracking_store: TrackingStore) -> None:
        totals = await tracking_store.session_cost_totals("nonexistent-session")
        assert totals["input_tokens"] == 0
        assert totals["output_tokens"] == 0
        assert totals["cost_usd"] == Decimal("0")
        assert totals["billed_cost_usd"] == Decimal("0")
        assert totals["runs_with_metrics"] == 0


class TestFormatSessionCostSummary:
    def test_renders_populated_totals(self) -> None:
        from printer.dashboard.routes._runs import format_session_cost_summary

        out = format_session_cost_summary(
            {
                "input_tokens": 1_500_000,
                "output_tokens": 250_000,
                "cost_usd": Decimal("12.34"),
                "billed_cost_usd": Decimal("0"),
                "runs_with_metrics": 42,
            }
        )
        assert out == {
            "cost": "$12.34",
            "billed": "",
            "tokens": "1.5M → 250k",
            "runs_counted": "42",
        }

    def test_renders_the_billed_part(self) -> None:
        from printer.dashboard.routes._runs import format_session_cost_summary

        out = format_session_cost_summary(
            {
                "input_tokens": 100,
                "output_tokens": 50,
                "cost_usd": Decimal("12.34"),
                "billed_cost_usd": Decimal("4.5"),
                "runs_with_metrics": 3,
            }
        )
        assert (out["cost"], out["billed"]) == ("$12.34", "$4.50")

    def test_no_runs_returns_dashes(self) -> None:
        from printer.dashboard.routes._runs import format_session_cost_summary

        out = format_session_cost_summary(
            {
                "input_tokens": 0,
                "output_tokens": 0,
                "cost_usd": Decimal("0"),
                "billed_cost_usd": Decimal("0"),
                "runs_with_metrics": 0,
            }
        )
        assert out["cost"] == "—"
        assert out["tokens"] == "—"
        assert out["runs_counted"] == "0"

    def test_runs_with_zero_cost_still_renders(self) -> None:
        """If runs contributed metrics but cost summed to $0.00, that's still legitimate display."""
        from printer.dashboard.routes._runs import format_session_cost_summary

        out = format_session_cost_summary(
            {
                "input_tokens": 100,
                "output_tokens": 50,
                "cost_usd": Decimal("0"),
                "billed_cost_usd": Decimal("0"),
                "runs_with_metrics": 3,
            }
        )
        assert out["cost"] == "$0.00"
        assert out["runs_counted"] == "3"


class TestDreamsWriteAgentRuns:
    async def test_create_dream_writes_agent_runs_row(self, tracking_store: TrackingStore) -> None:
        dream_id = await seed_dream(tracking_store, session_id="s1", cycle_id="c1", prompt="p")
        run = await tracking_store.get_agent_run(dream_id)
        assert run is not None
        assert run["agent_type"] == AgentRole.DREAMER.value
        assert run["session_id"] == "s1"
        assert run["cycle_id"] == "c1"
        assert run["status"] == AgentRunStatus.RUNNING.value

    async def test_complete_dream_updates_agent_runs(self, tracking_store: TrackingStore) -> None:
        dream_id = await seed_dream(tracking_store, session_id="s1", cycle_id="c1")
        await complete_seeded_dream(
            tracking_store,
            dream_id,
            status=AgentRunStatus.COMPLETED,
            duration_ms=1234,
            assessment="ok",
        )
        run = await tracking_store.get_agent_run(dream_id)
        assert run is not None
        assert run["status"] == AgentRunStatus.COMPLETED.value
        assert run["duration_ms"] == 1234

    async def test_dream_screen_writes_agent_runs_row(self, tracking_store: TrackingStore) -> None:
        screen_id = await seed_dream_screen(
            tracking_store, "s1", "c1", approved=True, reason="because", duration_ms=500
        )
        run = await tracking_store.get_agent_run(screen_id)
        assert run is not None
        assert run["agent_type"] == AgentRole.DREAMER_SCREEN.value
        assert run["status"] == "approved"
        assert run["duration_ms"] == 500


class TestWatcherChecksWriteAgentRuns:
    async def test_seed_watcher_check_writes_agent_runs_row(
        self, tracking_store: TrackingStore
    ) -> None:
        """The seed_watcher_check helper mirrors the production pattern of
        start/complete_agent_run + ``save_watcher_check_extras`` — verify the
        agent_runs header lands with the expected attribution."""

        class _Watcher:
            prompt = "watch"
            symbols: ClassVar[list[str]] = ["AAPL"]
            poll_seconds = 60
            baseline = ""

        watcher_id = await tracking_store.create_watcher(
            "s1", "c1", _Watcher(), triggers_json=EMPTY_TRIGGERS_JSON
        )
        check_id = await seed_watcher_check(
            tracking_store,
            watcher_id=watcher_id,
            check_number=1,
            triggered=True,
            summary="moved",
            duration_ms=250,
        )
        run = await tracking_store.get_agent_run(check_id)
        assert run is not None
        assert run["agent_type"] == AgentRole.WATCHER.value
        assert run["session_id"] == "s1"
        assert run["cycle_id"] == "c1"
        assert run["status"] == "triggered"
        assert run["duration_ms"] == 250


class TestOpsRunsWriteAgentRuns:
    async def test_agent_run_context_manager_writes_ops_row(
        self, tracking_store: TrackingStore
    ) -> None:
        async with tracking_store.agent_run(
            agent_type=AgentRole.OPS_MONITOR,
            session_id=None,
            cycle_id=None,
            prompt="p",
        ) as run:
            await tracking_store.save_ops_run_extras(run.id, assessment="all good")
        fetched = await tracking_store.get_agent_run(run.id)
        assert fetched is not None
        assert fetched["agent_type"] == AgentRole.OPS_MONITOR.value
        assert fetched["session_id"] is None
        assert fetched["cycle_id"] is None
        assert fetched["status"] == AgentRunStatus.COMPLETED.value
        assert fetched["prompt"] == "p"


class TestLightDreamWritesAgentRuns:
    async def test_agent_run_context_manager_writes_light_dream_row(
        self, tracking_store: TrackingStore
    ) -> None:
        async with tracking_store.agent_run(
            agent_type=AgentRole.LIGHT_DREAMER,
            session_id="s1",
            cycle_id="c1",
            prompt="p",
        ) as run:
            await tracking_store.save_running_memory_content(
                run_id=run.id, cycle_number=3, content="memory content"
            )
        fetched = await tracking_store.get_agent_run(run.id)
        assert fetched is not None
        assert fetched["agent_type"] == AgentRole.LIGHT_DREAMER.value
        assert fetched["session_id"] == "s1"
        assert fetched["status"] == "completed"
        assert fetched["duration_ms"] is not None


class TestListAndFilter:
    async def test_list_all_and_filter_by_type(self, tracking_store: TrackingStore) -> None:
        cycle_id = await tracking_store.create_cycle(
            harness="b", model="m", agent_role=AgentRole.AGENT, session_id="s1"
        )
        dream_id = await seed_dream(tracking_store, "s1", cycle_id)
        await tracking_store.start_agent_run(
            run_id="ops-1",
            agent_type=AgentRole.OPS_MONITOR,
            session_id=None,
            cycle_id=None,
            started_at=datetime(2026, 4, 19, tzinfo=UTC),
        )
        await tracking_store.save_ops_run_extras("ops-1", assessment=None)

        all_runs = await tracking_store.list_agent_runs()
        assert {r["id"] for r in all_runs} == {cycle_id, dream_id, "ops-1"}

        only_agent = await tracking_store.list_agent_runs(agent_types=[AgentRole.AGENT])
        assert len(only_agent) == 1
        assert only_agent[0]["id"] == cycle_id

        only_dream_and_ops = await tracking_store.list_agent_runs(
            agent_types=[AgentRole.DREAMER, AgentRole.OPS_MONITOR]
        )
        assert {r["id"] for r in only_dream_and_ops} == {dream_id, "ops-1"}

    async def test_filter_by_session(self, tracking_store: TrackingStore) -> None:
        c1 = await tracking_store.create_cycle(
            harness="b", model="m", agent_role=AgentRole.AGENT, session_id="s1"
        )
        await tracking_store.create_cycle(
            harness="b", model="m", agent_role=AgentRole.AGENT, session_id="s2"
        )
        s1_runs = await tracking_store.list_agent_runs(session_id="s1")
        assert {r["id"] for r in s1_runs} == {c1}
        assert await tracking_store.count_agent_runs(session_id="s1") == 1
        assert await tracking_store.count_agent_runs(session_id="s2") == 1
        assert await tracking_store.count_agent_runs() == 2

    async def test_null_started_at_sorts_last(self, tracking_store: TrackingStore) -> None:
        for run_id, started_at in [
            ("older", datetime(2026, 4, 18, tzinfo=UTC)),
            ("newer", datetime(2026, 4, 19, tzinfo=UTC)),
        ]:
            await tracking_store.start_agent_run(
                run_id=run_id,
                agent_type=AgentRole.OPS_MONITOR,
                session_id=None,
                cycle_id=None,
                started_at=started_at,
            )
        await tracking_store._conn.execute(
            "INSERT INTO agent_runs (id, agent_type, started_at, status, created_at) "
            "VALUES ('never-started', 'ops_monitor', NULL, 'running', '2026-04-20T00:00:00')"
        )
        runs = await tracking_store.list_agent_runs()
        assert [r["id"] for r in runs] == ["newer", "older", "never-started"]

    async def test_pagination(self, tracking_store: TrackingStore) -> None:
        ids = []
        for _ in range(5):
            ids.append(
                await tracking_store.create_cycle(
                    harness="b", model="m", agent_role=AgentRole.AGENT
                )
            )
        page_1 = await tracking_store.list_agent_runs(limit=2, offset=0)
        page_2 = await tracking_store.list_agent_runs(limit=2, offset=2)
        page_3 = await tracking_store.list_agent_runs(limit=2, offset=4)
        assert len(page_1) == 2
        assert len(page_2) == 2
        assert len(page_3) == 1
        seen = {r["id"] for r in page_1 + page_2 + page_3}
        assert seen == set(ids)


class TestParentRunId:
    async def test_round_trip_via_start_agent_run(self, tracking_store: TrackingStore) -> None:
        await tracking_store.start_agent_run(
            run_id="child-1",
            agent_type=AgentRole.ADVISOR,
            session_id="s1",
            cycle_id="c1",
            started_at=datetime(2026, 5, 25, tzinfo=UTC),
            parent_run_id="parent-1",
        )
        fetched = await tracking_store.get_agent_run("child-1")
        assert fetched is not None
        assert fetched["parent_run_id"] == "parent-1"

    async def test_get_latest_child_run_returns_most_recent(
        self, tracking_store: TrackingStore
    ) -> None:
        for run_id, started in (
            ("c-old", datetime(2026, 5, 25, tzinfo=UTC)),
            ("c-new", datetime(2026, 5, 25, 1, tzinfo=UTC)),
        ):
            await tracking_store.start_agent_run(
                run_id=run_id,
                agent_type=AgentRole.ADVISOR,
                session_id="s1",
                cycle_id="c1",
                started_at=started,
                parent_run_id="parent-1",
            )
        latest = await tracking_store.get_latest_child_run("parent-1", AgentRole.ADVISOR)
        assert latest is not None
        assert latest["id"] == "c-new"

    async def test_get_latest_child_run_filters_by_agent_type(
        self, tracking_store: TrackingStore
    ) -> None:
        await tracking_store.start_agent_run(
            run_id="advisor-1",
            agent_type=AgentRole.ADVISOR,
            session_id="s1",
            cycle_id="c1",
            started_at=datetime(2026, 5, 25, tzinfo=UTC),
            parent_run_id="parent-1",
        )
        await tracking_store.start_agent_run(
            run_id="optimizer-1",
            agent_type=AgentRole.OPTIMIZER,
            session_id="s1",
            cycle_id="c1",
            started_at=datetime(2026, 5, 25, 1, tzinfo=UTC),
            parent_run_id="parent-1",
        )
        latest = await tracking_store.get_latest_child_run("parent-1", AgentRole.ADVISOR)
        assert latest is not None
        assert latest["id"] == "advisor-1"

    async def test_get_latest_child_run_returns_none_when_no_match(
        self, tracking_store: TrackingStore
    ) -> None:
        latest = await tracking_store.get_latest_child_run("missing", AgentRole.ADVISOR)
        assert latest is None


class TestToolCallsByRun:
    async def test_filters_by_run_id_and_paginates(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("s1", "t", "claude_agent_sdk", "opus")
        cycle_id = await tracking_store.create_cycle(
            harness="b", model="m", agent_role=AgentRole.AGENT, session_id="s1"
        )
        run_a = "run-aaa"
        run_b = "run-bbb"
        for i in range(3):
            await tracking_store.log_tool_call(
                cycle_id=cycle_id,
                tool_name=f"a{i}",
                args_json="{}",
                duration_ms=100,
                run_id=run_a,
            )
        await tracking_store.log_tool_call(
            cycle_id=cycle_id,
            tool_name="b0",
            args_json="{}",
            duration_ms=100,
            run_id=run_b,
        )

        assert await tracking_store.count_tool_calls_by_run(run_a) == 3
        assert await tracking_store.count_tool_calls_by_run(run_b) == 1

        page1 = await tracking_store.get_tool_calls_by_run(run_a, limit=2, offset=0)
        page2 = await tracking_store.get_tool_calls_by_run(run_a, limit=2, offset=2)
        assert len(page1) == 2
        assert len(page2) == 1
        assert {c.tool_name for c in page1 + page2} == {"a0", "a1", "a2"}

    async def test_empty_when_no_matches(self, tracking_store: TrackingStore) -> None:
        assert await tracking_store.count_tool_calls_by_run("nope") == 0
        assert await tracking_store.get_tool_calls_by_run("nope") == []


class TestRunDetailPage:
    async def test_renders_for_cycle(
        self,
        tracking_store: TrackingStore,
        make_app: Callable[[], FastAPI],
    ) -> None:
        session_id = await tracking_store.create_session(
            "sess-cycle", "t", "claude_agent_sdk", "opus"
        )
        cycle_id = await tracking_store.create_cycle(
            harness="b",
            model="m",
            agent_role=AgentRole.AGENT,
            prompt="do stuff",
            session_id=session_id,
        )
        await tracking_store.complete_cycle(cycle_id, CycleStatus.COMPLETED)
        async with _client(make_app()) as client:
            resp = await client.get(f"/runs/{cycle_id}")
        assert resp.status_code == 200
        assert "Run" in resp.text
        assert status_badge_html("completed", "") in resp.text
        assert "do stuff" in resp.text
        # Not running → no streaming block
        assert "sse-connect" not in resp.text

    async def test_renders_for_dream(
        self,
        tracking_store: TrackingStore,
        make_app: Callable[[], FastAPI],
    ) -> None:
        dream_id = await seed_dream(tracking_store, "s1", "c1", prompt="deep thoughts")
        await complete_seeded_dream(
            tracking_store, dream_id, status=AgentRunStatus.COMPLETED, duration_ms=200
        )
        async with _client(make_app()) as client:
            resp = await client.get(f"/runs/{dream_id}")
        assert resp.status_code == 200
        assert "dreamer" in resp.text
        assert "deep thoughts" in resp.text

    async def test_renders_for_ops_monitor(
        self,
        tracking_store: TrackingStore,
        make_app: Callable[[], FastAPI],
    ) -> None:
        await tracking_store.start_agent_run(
            run_id="ops-x",
            agent_type=AgentRole.OPS_MONITOR,
            session_id=None,
            cycle_id=None,
            started_at=datetime(2026, 4, 19, tzinfo=UTC),
            prompt="analysis prompt",
        )
        await tracking_store.save_ops_run_extras("ops-x", assessment="ok")
        await tracking_store.complete_agent_run(
            "ops-x",
            status=AgentRunStatus.COMPLETED.value,
            ended_at=datetime(2026, 4, 19, 0, 0, 1, tzinfo=UTC),
            duration_ms=100,
        )
        async with _client(make_app()) as client:
            resp = await client.get("/runs/ops-x")
        assert resp.status_code == 200
        assert "ops monitor" in resp.text
        assert "analysis prompt" in resp.text

    async def test_shows_a_failed_role_runs_error(
        self,
        tracking_store: TrackingStore,
        make_app: Callable[[], FastAPI],
    ) -> None:
        for run_id, error in (("ld-failed", "Agent timed out after 60.0s"), ("ld-ok", None)):
            await record_agent_run(
                tracking_store,
                run_id=run_id,
                agent_type=AgentRole.LIGHT_DREAMER,
                session_id=None,
                cycle_id=None,
                started_at=datetime(2026, 4, 19, tzinfo=UTC),
                ended_at=datetime(2026, 4, 19, 0, 1, tzinfo=UTC),
                duration_ms=60_000,
                status=(AgentRunStatus.FAILED if error else AgentRunStatus.COMPLETED).value,
                error=error,
            )
        async with _client(make_app()) as client:
            page = (await client.get("/runs/ld-failed")).text
            header = (await client.get("/partials/runs/ld-failed/header")).text
            ok = (await client.get("/runs/ld-ok")).text
        error_card = '<pre class="prewrap negative">Agent timed out after 60.0s</pre>'
        assert error_card in page
        assert error_card in header
        assert "<h4>Error</h4>" not in ok

    async def test_streaming_block_present_when_running(
        self,
        tracking_store: TrackingStore,
        make_app: Callable[[], FastAPI],
    ) -> None:
        session_id = await tracking_store.create_session(
            "sess-run", "t", "claude_agent_sdk", "opus"
        )
        cycle_id = await tracking_store.create_cycle(
            harness="b", model="m", agent_role=AgentRole.AGENT, session_id=session_id
        )
        # Leave cycle in RUNNING state
        async with _client(make_app()) as client:
            resp = await client.get(f"/runs/{cycle_id}")
        assert resp.status_code == 200
        assert f"/sse/runs/{cycle_id}/output" in resp.text
        # Running runs skip the static pre-render — SSE populates from seq 0.
        # If the initial HTML also contained formatted events, they'd duplicate.
        assert 'sse-swap="output" hx-swap="beforeend"></div>' in resp.text

    async def test_404_for_unknown_run(
        self,
        make_app: Callable[[], FastAPI],
    ) -> None:
        async with _client(make_app()) as client:
            resp = await client.get("/runs/does-not-exist")
        assert resp.status_code == 404

    async def test_list_rejects_invalid_agent_type_without_crashing(
        self,
        make_app: Callable[[], FastAPI],
    ) -> None:
        async with _client(make_app()) as client:
            resp = await client.get("/runs?agent_type=not-a-real-type")
        assert resp.status_code == 200

    async def test_list_refresh_and_paging_keep_the_filters(
        self,
        tracking_store: TrackingStore,
        make_app: Callable[[], FastAPI],
    ) -> None:
        """The table's refresh and its Next button fetch the filtered runs, read
        as the browser reads the attributes."""
        for run_id, agent_type, session_id in (
            ("ld-1", AgentRole.LIGHT_DREAMER, "s1"),
            ("ld-2", AgentRole.LIGHT_DREAMER, "s1"),
            ("ld-other", AgentRole.LIGHT_DREAMER, "s2"),
            ("dream-1", AgentRole.DREAMER, "s1"),
        ):
            await record_agent_run(
                tracking_store,
                run_id=run_id,
                agent_type=agent_type,
                session_id=session_id,
                cycle_id=None,
                started_at=datetime(2026, 4, 19, tzinfo=UTC),
                ended_at=datetime(2026, 4, 19, 0, 1, tzinfo=UTC),
                duration_ms=60_000,
                status=AgentRunStatus.COMPLETED.value,
            )

        def table_url(page: str) -> str:
            return html.unescape(re.findall(r'hx-get="(/partials/runs\?[^"]*)"', page)[0])

        def runs_listed(page: str) -> set[str]:
            return set(re.findall(r'href="/runs/([^"]+)"', page))

        async with _client(make_app()) as client:
            listing = (await client.get("/runs?agent_type=light_dreamer&session_id=s1")).text
            refreshed = (await client.get(table_url(listing))).text
            first = (
                await client.get("/partials/runs?per_page=1&agent_type=light_dreamer&session_id=s1")
            ).text
            next_button = html.unescape(re.findall(r'hx-get="([^"]*page=2)"', first)[0])
            second = (await client.get(next_button)).text

        assert runs_listed(refreshed) == {"ld-1", "ld-2"}
        assert runs_listed(first) | runs_listed(second) == {"ld-1", "ld-2"}

    async def test_billed_cost_is_labelled_billed(
        self,
        tracking_store: TrackingStore,
        make_app: Callable[[], FastAPI],
    ) -> None:
        """The runs table and the session header mark billed API-key spend; a
        session with only list-price estimates shows no such label."""
        billed_sid = await seed_session(tracking_store)
        estimated_sid = await seed_session(tracking_store)
        for run_id, session_id, billed in (
            ("run-billed", billed_sid, True),
            ("run-est", billed_sid, None),
            ("run-est-only", estimated_sid, None),
        ):
            await _seed_cost(tracking_store, run_id, "1.5", billed=billed, session_id=session_id)

        async with _client(make_app()) as client:
            listing = (await client.get("/runs")).text
            billed_page = (await client.get(f"/sessions/{billed_sid}")).text
            estimated_page = (await client.get(f"/sessions/{estimated_sid}")).text

        cells = dict(
            re.findall(r'href="/runs/([^"]+)".*?<td class="dim">\$[\d.]+(.*?)</td>', listing, re.S)
        )
        assert cells["run-billed"] == " <small>billed</small>"
        assert cells["run-est"] == cells["run-est-only"] == ""
        assert "$3.00 <small>($1.50 billed)</small>" in billed_page
        assert "$1.50 of it billed API-key spend" in billed_page
        assert "billed" not in estimated_page


class TestAgentRunContextManager:
    async def test_happy_path_writes_and_completes(self, tracking_store: TrackingStore) -> None:
        async with tracking_store.agent_run(
            agent_type=AgentRole.AGENT,
            session_id="s1",
            cycle_id="c1",
            prompt="hi",
        ) as run:
            run_id_captured = run.id
            fetched_mid = await tracking_store.get_agent_run(run.id)
            assert fetched_mid is not None
            assert fetched_mid["status"] == "running"
            run.result_json = '{"ok": true}'
        final = await tracking_store.get_agent_run(run_id_captured)
        assert final is not None
        assert final["status"] == "completed"
        assert final["duration_ms"] is not None
        assert final["prompt"] == "hi"
        assert final["result_json"] == '{"ok": true}'

    async def test_exception_marks_failed(self, tracking_store: TrackingStore) -> None:
        class BoomError(RuntimeError):
            pass

        captured_id: str | None = None
        with pytest.raises(BoomError):
            async with tracking_store.agent_run(
                agent_type=AgentRole.AGENT,
                session_id="s1",
                cycle_id="c1",
            ) as run:
                captured_id = run.id
                raise BoomError("boom")
        assert captured_id is not None
        fetched = await tracking_store.get_agent_run(captured_id)
        assert fetched is not None
        assert fetched["status"] == "failed"
        assert fetched["ended_at"] is not None

    async def test_cancelled_marks_cancelled(self, tracking_store: TrackingStore) -> None:
        import asyncio as _asyncio

        captured_id: str | None = None
        with pytest.raises(_asyncio.CancelledError):
            async with tracking_store.agent_run(
                agent_type=AgentRole.AGENT,
                session_id="s1",
                cycle_id="c1",
            ) as run:
                captured_id = run.id
                raise _asyncio.CancelledError()
        assert captured_id is not None
        fetched = await tracking_store.get_agent_run(captured_id)
        assert fetched is not None
        assert fetched["status"] == "cancelled"


class TestUpdateAgentRun:
    """Direct coverage of RunsMixin.update_agent_run — the post-hoc semantic
    status / result_json overwrite path used by watcher and dream-screen."""

    async def test_status_only_overwrite(self, tracking_store: TrackingStore) -> None:
        async with tracking_store.agent_run(
            agent_type=AgentRole.WATCHER,
            session_id="s1",
            cycle_id="c1",
            prompt="",
        ) as run:
            run_id = run.id
        await tracking_store.update_agent_run(run_id, status=AgentRunStatus.FAILED)
        row = await tracking_store.get_agent_run(run_id)
        assert row is not None
        assert row["status"] == "failed"

    async def test_result_json_only_overwrite(self, tracking_store: TrackingStore) -> None:
        async with tracking_store.agent_run(
            agent_type=AgentRole.WATCHER,
            session_id="s1",
            cycle_id="c1",
            prompt="",
        ) as run:
            run_id = run.id
            run.result_json = '{"first": true}'
        await tracking_store.update_agent_run(run_id, result_json='{"second": true}')
        row = await tracking_store.get_agent_run(run_id)
        assert row is not None
        # status untouched, result_json replaced
        assert row["status"] == "completed"
        assert row["result_json"] == '{"second": true}'

    async def test_both_at_once(self, tracking_store: TrackingStore) -> None:
        async with tracking_store.agent_run(
            agent_type=AgentRole.WATCHER,
            session_id="s1",
            cycle_id="c1",
            prompt="",
        ) as run:
            run_id = run.id
        await tracking_store.update_agent_run(
            run_id, status=AgentRunStatus.CANCELLED, result_json='{"x": 1}'
        )
        row = await tracking_store.get_agent_run(run_id)
        assert row is not None
        assert row["status"] == "cancelled"
        assert row["result_json"] == '{"x": 1}'

    async def test_no_args_early_return(self, tracking_store: TrackingStore) -> None:
        async with tracking_store.agent_run(
            agent_type=AgentRole.WATCHER,
            session_id="s1",
            cycle_id="c1",
            prompt="",
        ) as run:
            run_id = run.id
        # Should not raise and should not mutate the row.
        await tracking_store.update_agent_run(run_id)
        row = await tracking_store.get_agent_run(run_id)
        assert row is not None
        assert row["status"] == "completed"

    async def test_missing_id_is_noop(self, tracking_store: TrackingStore) -> None:
        """No matching row → UPDATE silently affects nothing; no exception."""
        await tracking_store.update_agent_run(
            "does-not-exist", status=AgentRunStatus.FAILED, result_json='{"x": 1}'
        )
        assert await tracking_store.get_agent_run("does-not-exist") is None


class TestRunsListDetailUrl:
    async def test_all_rows_link_to_generic_detail(self) -> None:
        """Every /runs row — known or unknown agent type — clicks through to /runs/{id}."""
        from printer.dashboard.routes._runs import build_run_rows
        from printer.support.types import AgentRole

        rows = build_run_rows(
            [
                {
                    "id": "cycle-abc",
                    "agent_type": AgentRole.AGENT.value,
                    "session_id": "s1",
                    "cycle_id": "cycle-abc",
                    "started_at": "2026-04-19T00:00:00",
                    "ended_at": None,
                    "duration_ms": None,
                    "status": "running",
                    "prompt": None,
                    "result_json": None,
                    "created_at": "2026-04-19T00:00:00",
                    "input_tokens": None,
                    "output_tokens": None,
                    "cache_read_input_tokens": None,
                    "cache_creation_input_tokens": None,
                    "peak_context_tokens": None,
                    "cost_usd": None,
                    "exposed_tools": None,
                    "parent_run_id": None,
                    "error": None,
                    "budget_calls": None,
                    "budget_chars": None,
                    "budget_call_limit": None,
                    "budget_char_limit": None,
                    "budget_delegate_call_limit": None,
                    "budget_delegate_char_limit": None,
                    "budget_refusals": None,
                    "budget_exhausted": None,
                    "build_sha": None,
                    "harness": None,
                    "model": None,
                    "effort": None,
                    "billed": False,
                },
                {
                    "id": "new-type-1",
                    "agent_type": "future_agent_type",
                    "session_id": None,
                    "cycle_id": None,
                    "started_at": "2026-04-19T00:00:00",
                    "ended_at": None,
                    "duration_ms": None,
                    "status": "running",
                    "prompt": None,
                    "result_json": None,
                    "created_at": "2026-04-19T00:00:00",
                    "input_tokens": None,
                    "output_tokens": None,
                    "cache_read_input_tokens": None,
                    "cache_creation_input_tokens": None,
                    "peak_context_tokens": None,
                    "cost_usd": None,
                    "exposed_tools": None,
                    "parent_run_id": None,
                    "error": None,
                    "budget_calls": None,
                    "budget_chars": None,
                    "budget_call_limit": None,
                    "budget_char_limit": None,
                    "budget_delegate_call_limit": None,
                    "budget_delegate_char_limit": None,
                    "budget_refusals": None,
                    "budget_exhausted": None,
                    "build_sha": None,
                    "harness": None,
                    "model": None,
                    "effort": None,
                    "billed": False,
                },
            ],
            sessions={"s1"},
        )
        assert rows[0]["detail_url"] == "/runs/cycle-abc"
        assert rows[1]["detail_url"] == "/runs/new-type-1"


class TestRunsSessionColumn:
    async def test_links_only_a_real_session(
        self, tracking_store: TrackingStore, make_app: Callable[[], FastAPI]
    ) -> None:
        """The ops monitor's runs carry a placeholder session id: a dash, not a dead link."""
        from printer.agents.background.ops_monitor import OPS_SESSION_ID

        sid = await tracking_store.create_session("sess-real", "t", "claude_agent_sdk", "opus")
        for run_id, session_id in (("run-real", sid), ("run-ops", OPS_SESSION_ID)):
            await tracking_store.start_agent_run(
                run_id=run_id,
                agent_type=AgentRole.OPS_MONITOR,
                session_id=session_id,
                cycle_id=None,
                started_at=datetime(2026, 4, 19, tzinfo=UTC),
            )
        async with _client(make_app()) as client:
            page = (await client.get("/partials/runs")).text
        assert f'<a href="/sessions/{sid}">' in page
        assert f"/sessions/{OPS_SESSION_ID}" not in page

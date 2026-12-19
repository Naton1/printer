"""Tests for the advisor — invoke_advisor helper + consult_advisor tool."""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock

import pytest

from printer.agents.sleep.watcher_spec import WatcherSpec
from printer.harnesses.base import AgentResult
from printer.mcp.run_context import RunContextRegistry
from printer.mcp.tools.meta import advisor as advisor_module
from printer.mcp.tools.meta.advisor import (
    AdvisorVerdict,
    PriorVerdict,
    _format_user_prompt,
    consult_advisor,
    invoke_advisor,
)
from printer.support.types import AgentRole
from printer.tracking.store import TrackingStore


async def _run_invoke(
    harness: AsyncMock, store: TrackingStore, **overrides: Any
) -> AdvisorVerdict | None:
    """Wrapper passing sane defaults for every test."""
    from tests.helpers import make_settings

    kwargs = {
        "advisor_harness": harness,
        "store": store,
        "settings": make_settings(),
        "session_id": "test-session",
        "cycle_id": "test-cycle",
        "question": "Is this fire justified?",
        "evidence": "SPY just printed 719.95",
        "proposed_decision": "trigger because 719.95 < 720",
        "run_context_registry": RunContextRegistry(),
        "mcp_http_url": "http://127.0.0.1:0/mcp",
        "watch": None,
    }
    kwargs.update(overrides)
    return await invoke_advisor(**kwargs)


class TestInvokeAdvisor:
    async def test_agree_returns_verdict(
        self, mock_harness: AsyncMock, tracking_store: TrackingStore
    ) -> None:
        verdict = AdvisorVerdict(agree=True, reason="Clean cross under 720.")
        mock_harness.run.return_value = AgentResult(
            output="", exit_code=0, structured_output=verdict
        )

        result = await _run_invoke(mock_harness, tracking_store)

        assert result is not None
        assert result.agree is True
        assert "Clean cross" in result.reason

    async def test_disagree_returns_verdict(
        self, mock_harness: AsyncMock, tracking_store: TrackingStore
    ) -> None:
        verdict = AdvisorVerdict(
            agree=False,
            reason="Threshold crossed by <0.1% on a stale quote.",
            suggested_action="wait for confirmation",
        )
        mock_harness.run.return_value = AgentResult(
            output="", exit_code=0, structured_output=verdict
        )

        result = await _run_invoke(mock_harness, tracking_store)

        assert result is not None
        assert result.agree is False
        assert "stale quote" in result.reason
        assert result.suggested_action == "wait for confirmation"

    async def test_harness_error_returns_none(
        self, mock_harness: AsyncMock, tracking_store: TrackingStore
    ) -> None:
        """ConnectionError (in EXPECTED_AGENT_ERRORS) → None."""
        mock_harness.run.side_effect = ConnectionError("advisor unreachable")

        result = await _run_invoke(mock_harness, tracking_store)

        assert result is None

    async def test_no_structured_output_returns_none(
        self, mock_harness: AsyncMock, tracking_store: TrackingStore
    ) -> None:
        mock_harness.run.return_value = AgentResult(output="", exit_code=0, structured_output=None)

        result = await _run_invoke(mock_harness, tracking_store)

        assert result is None

    async def test_noop_harness_short_circuits_to_none(self, tracking_store: TrackingStore) -> None:
        """Scripted strategies substitute NOOP for the advisor role; ``invoke_advisor``
        must return None instead of calling NoOp (which would return a field-less
        AdvisorVerdict that AttributeErrors on ``.agree`` downstream)."""
        from printer.harnesses.noop import NoOpHarness

        result = await _run_invoke(cast(AsyncMock, NoOpHarness()), tracking_store)
        assert result is None

    async def test_records_agent_run(
        self, mock_harness: AsyncMock, tracking_store: TrackingStore
    ) -> None:
        """Successful call records an ADVISOR row in agent_runs."""
        verdict = AdvisorVerdict(agree=True, reason="ok")
        mock_harness.run.return_value = AgentResult(
            output="", exit_code=0, structured_output=verdict
        )

        await _run_invoke(mock_harness, tracking_store)

        cursor = await tracking_store._conn.execute(
            "SELECT agent_type, session_id, result_json FROM agent_runs"
        )
        rows = list(await cursor.fetchall())
        assert len(rows) == 1
        assert rows[0]["agent_type"] == AgentRole.ADVISOR.value
        assert rows[0]["session_id"] == "test-session"
        assert '"agree":true' in (rows[0]["result_json"] or "")

    async def test_records_parent_run_id(
        self, mock_harness: AsyncMock, tracking_store: TrackingStore
    ) -> None:
        """``parent_run_id`` is persisted so the dashboard can link from the
        triggering watcher check back to this verdict."""
        verdict = AdvisorVerdict(agree=True, reason="ok")
        mock_harness.run.return_value = AgentResult(
            output="", exit_code=0, structured_output=verdict
        )

        await _run_invoke(mock_harness, tracking_store, parent_run_id="check-123")

        cursor = await tracking_store._conn.execute(
            "SELECT parent_run_id FROM agent_runs WHERE agent_type = ?",
            (AgentRole.ADVISOR.value,),
        )
        row = await cursor.fetchone()
        assert row is not None
        assert row["parent_run_id"] == "check-123"

    async def test_sdk_harness_registers_mcp_session(
        self, mock_harness: AsyncMock, tracking_store: TrackingStore
    ) -> None:
        """The SDK routes structured output through submit_output (needs_output_model),
        so the advisor registers a scoped MCP session for it even with no market tools.
        submit_output is visible to the SDK, so the 1-tool session doesn't abort."""
        from printer.support.types import AgentHarnessType

        mock_harness.harness_type = AgentHarnessType.CLAUDE_AGENT_SDK
        verdict = AdvisorVerdict(agree=True, reason="ok")
        mock_harness.run.return_value = AgentResult(
            output="", exit_code=0, structured_output=verdict
        )

        await _run_invoke(mock_harness, tracking_store)
        call_kwargs = mock_harness.run.await_args.kwargs
        assert not call_kwargs["mcp_config"].is_empty

    async def test_native_channel_harness_skips_mcp_session(
        self, mock_harness: AsyncMock, tracking_store: TrackingStore
    ) -> None:
        """Codex keeps its native --output-schema channel, so with no market tools the
        advisor skips the MCP session — registering submit_output (hidden for codex) would
        resolve to an empty allowlist and abort with a misleading 'trading server failed'."""
        from printer.support.types import AgentHarnessType

        mock_harness.harness_type = AgentHarnessType.CODEX
        verdict = AdvisorVerdict(agree=True, reason="ok")
        mock_harness.run.return_value = AgentResult(
            output="", exit_code=0, structured_output=verdict
        )

        registry = RunContextRegistry()
        await _run_invoke(mock_harness, tracking_store, run_context_registry=registry)
        assert len(registry) == 0
        call_kwargs = mock_harness.run.await_args.kwargs
        assert call_kwargs["mcp_config"].is_empty

    async def test_native_harness_gets_mcp_session_for_market_tools(
        self, mock_harness: AsyncMock, tracking_store: TrackingStore
    ) -> None:
        """Native-channel harnesses still get an MCP session when markets are
        passed — that's how the advisor reaches read-only market-data tools to
        verify a price, regardless of harness."""
        from printer.support.types import AgentHarnessType, MarketType

        mock_harness.harness_type = AgentHarnessType.CLAUDE_AGENT_SDK
        verdict = AdvisorVerdict(agree=True, reason="ok")
        mock_harness.run.return_value = AgentResult(
            output="", exit_code=0, structured_output=verdict
        )

        await _run_invoke(mock_harness, tracking_store, market_types=frozenset({MarketType.STOCKS}))
        call_kwargs = mock_harness.run.await_args.kwargs
        assert not call_kwargs["mcp_config"].is_empty

    async def test_submit_output_harness_still_registers_mcp_session(
        self, mock_harness: AsyncMock, tracking_store: TrackingStore
    ) -> None:
        """An SDK advisor keeps its scoped MCP run context — submit_output is the
        channel it actually uses to deliver structured output."""
        from printer.support.types import AgentHarnessType

        mock_harness.harness_type = AgentHarnessType.CLAUDE_AGENT_SDK
        verdict = AdvisorVerdict(agree=True, reason="ok")
        mock_harness.run.return_value = AgentResult(
            output="", exit_code=0, structured_output=verdict
        )

        await _run_invoke(mock_harness, tracking_store)
        call_kwargs = mock_harness.run.await_args.kwargs
        assert not call_kwargs["mcp_config"].is_empty


_FORMAT_BASE = {
    "question": "Verify the fire.",
    "evidence": "benzinga — Trump on Iran negotiations",
    "proposed_decision": "alpaca_news: trigger",
}


def _watch(prompt: str = "Wake on signed MOU only.", baseline: str = "") -> WatcherSpec:
    return WatcherSpec(prompt=prompt, symbols=[], baseline=baseline)


class TestFormatUserPrompt:
    def test_now_section_first_with_utc(self) -> None:
        out = _format_user_prompt(**_FORMAT_BASE, watch=None)
        now_idx = out.index("## Now")
        question_idx = out.index("## Question / Uncertainty")
        assert now_idx < question_idx
        now_line = out.split("\n", 2)[1]
        assert "UTC" in now_line

    def test_optional_sections_omitted_without_a_watch(self) -> None:
        out = _format_user_prompt(**_FORMAT_BASE, watch=None)
        assert "Watcher's stated criteria" not in out
        assert "Baseline" not in out
        assert "Earlier verdicts" not in out
        assert "## Evidence gathered so far" in out

    def test_watch_renders_criteria_then_baseline(self) -> None:
        out = _format_user_prompt(**_FORMAT_BASE, watch=_watch(baseline="MOU unsigned per NYT."))
        criteria_idx = out.index("## Watcher's stated criteria")
        baseline_idx = out.index("## Baseline")
        evidence_idx = out.index("## Evidence gathered so far")
        assert criteria_idx < baseline_idx < evidence_idx
        assert "Wake on signed MOU only." in out
        assert "MOU unsigned per NYT." in out

    def test_empty_baseline_omitted(self) -> None:
        out = _format_user_prompt(**_FORMAT_BASE, watch=_watch())
        assert "## Watcher's stated criteria" in out
        assert "Baseline" not in out

    def test_prior_vetoes_render_before_evidence(self) -> None:
        at = datetime(2026, 9, 7, 0, 8, tzinfo=UTC)
        out = _format_user_prompt(
            **_FORMAT_BASE,
            watch=_watch(baseline="SHY 81.89 at close."),
            prior_vetoes=[
                PriorVerdict(
                    at,
                    "SHY ask 81.75 below 81.80 (bid 81.56 x 100 / ask 81.75 x 200)",
                    "19c spread",
                ),
                PriorVerdict(at.replace(minute=29), "SHY ask 81.75 below 81.80", "same thin print"),
            ],
        )
        baseline_idx = out.index("## Baseline")
        vetoes_idx = out.index("## Earlier verdicts on this same trigger")
        evidence_idx = out.index("## Evidence gathered so far")
        assert baseline_idx < vetoes_idx < evidence_idx
        assert (
            "- Monday, 2026-09-07 00:08 UTC — proposed: SHY ask 81.75 below 81.80 "
            "(bid 81.56 x 100 / ask 81.75 x 200) — rejected: 19c spread"
        ) in out
        assert (
            "- Monday, 2026-09-07 00:29 UTC — proposed: SHY ask 81.75 below 81.80 "
            "— rejected: same thin print"
        ) in out
        assert "same quote picture gets the same verdict" in out


class TestConsultAdvisorContext:
    """A voluntary consult judges against the same watch criteria and baseline
    as the automatic pre-wake verification it stands in for."""

    async def _consult(
        self, monkeypatch: pytest.MonkeyPatch, watch: WatcherSpec | None
    ) -> dict[str, Any]:
        from tests.helpers import make_ctx, make_run_context, make_settings

        parent = make_run_context(role=AgentRole.WATCHER, run_id="check-1", watch=watch)
        invoke = AsyncMock(return_value=AdvisorVerdict(agree=True, reason="ok"))
        monkeypatch.setattr(advisor_module, "invoke_advisor", invoke)
        monkeypatch.setattr(advisor_module, "resolve_run_context_from_request", lambda _: parent)
        lifespan = SimpleNamespace(
            registry=RunContextRegistry(),
            settings=make_settings(),
            role_harness=MagicMock(),
            tracker=MagicMock(),
            mcp_http_url="http://127.0.0.1:0/mcp",
        )
        await consult_advisor(
            question="q", evidence="e", proposed_decision="p", ctx=make_ctx(lifespan)
        )
        invoke.assert_awaited_once()
        return cast(dict[str, Any], invoke.call_args.kwargs)

    async def test_forwards_the_watch(self, monkeypatch: pytest.MonkeyPatch) -> None:
        watch = _watch(baseline="Houthi Yanbu claim unconfirmed as of 20:00 UTC.")
        assert (await self._consult(monkeypatch, watch))["watch"] is watch

    async def test_context_without_a_watch_consults_without_one(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Dashboard tool tests build a watcher-role context with no watch."""
        assert (await self._consult(monkeypatch, None))["watch"] is None

"""Tests for the unified role-agent runner."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
import structlog
from pydantic import BaseModel, ConfigDict

from printer.agents.role_run import (
    RoleRunResult,
    RoleRunSpec,
    RoleTools,
    run_role_agent,
    run_tracked_completion,
)
from printer.config import RiskLimits, Settings
from printer.harnesses.base import AgentResult, CompletionResult, EventSink
from printer.mcp.run_context import (
    AgentRunContext,
    McpConfig,
    RunContextRegistry,
    StrategyToolFilters,
)
from printer.support.admission import CompletionPool
from printer.support.credentials import Credentials
from printer.support.types import AgentHarnessType, AgentRole, ToolAccess
from printer.tracking.store import TrackingStore
from tests.helpers import make_settings

MCP_URL = "http://127.0.0.1:9090/mcp"


class _OutModel(BaseModel):
    """Minimal structured-output model for testing."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    value: str = ""


class _OtherModel(BaseModel):
    """Different model — used to verify isinstance-mismatch handling."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    other: str = ""


class _FakeHarness:
    """In-process harness double that returns a configurable AgentResult."""

    def __init__(
        self,
        *,
        result: AgentResult | None = None,
        results: Sequence[AgentResult] | None = None,
        exc: BaseException | None = None,
        credentials: Credentials | None = None,
        harness_type: AgentHarnessType = AgentHarnessType.NOOP,
        completion_text: str = "",
        completion_delay: float = 0.0,
        completion_exc: BaseException | None = None,
        streamed_usage: dict[str, str] | None = None,
    ) -> None:
        self.harness_type = harness_type
        self.model = "fake"
        self.effort = "low"
        self.result = result
        # One result per call, for retry tests; the last one repeats.
        self.results = list(results) if results is not None else []
        self.exc = exc
        # Written into the caller's UsageCapture before returning/raising,
        # simulating a harness that streamed usage before dying.
        self.streamed_usage = streamed_usage
        self.credentials = credentials
        self.calls: list[dict[str, Any]] = []
        self._completion_text = completion_text
        self._completion_delay = completion_delay
        self._completion_exc = completion_exc
        # When set, completions block on this instead of sleeping — lets a test
        # pin concurrency deterministically instead of racing wall-clock delays.
        self.completion_gate: asyncio.Event | None = None
        # Completion instrumentation — what budget each call got, and how many overlapped.
        self.timeouts: list[float] = []
        self.live = 0
        self.peak = 0

    async def run(
        self,
        prompt: str,
        mcp_config: McpConfig,
        session_id: str,
        *,
        spawn: object = None,
        tool_access: ToolAccess = ToolAccess.RESTRICTED,
        output: EventSink,
        timeout: float | None = None,
        system_prompt: str = "",
        output_model: type[BaseModel] | None = None,
        subagents: Sequence[Any] = (),
        workspace: Path | None = None,
        output_capture: Any = None,
        notices: Any = None,
        usage_capture: Any = None,
    ) -> AgentResult:
        self.calls.append(
            {
                "prompt": prompt,
                "mcp_config": mcp_config,
                "session_id": session_id,
                "tool_access": tool_access,
                "timeout": timeout,
                "output_model": output_model,
                "output_capture": output_capture,
                "notices": notices,
                "usage_capture": usage_capture,
                "subagents": subagents,
            }
        )
        if self.streamed_usage is not None and usage_capture is not None:
            usage_capture.metadata = dict(self.streamed_usage)
        if self.exc is not None:
            raise self.exc
        if self.results:
            return self.results[len(self.calls) - 1]
        return self.result or AgentResult(output="", exit_code=0)

    async def complete(
        self, prompt: str, *, spawn: object = None, timeout: float = 60
    ) -> CompletionResult:
        self.timeouts.append(timeout)
        self.live += 1
        self.peak = max(self.peak, self.live)
        if self.completion_gate is not None:
            await self.completion_gate.wait()
        elif self._completion_delay:
            await asyncio.sleep(self._completion_delay)
        self.live -= 1
        if self._completion_exc is not None:
            raise self._completion_exc
        return CompletionResult(text=self._completion_text)


def _run_context() -> AgentRunContext:
    """Minimal sleep-agent AgentRunContext for the helper-managed MCP path."""
    return AgentRunContext(
        cycle_id="c1",
        session_id="s1",
        strategy_name="test",
        read_only=True,
        risk_overrides=RiskLimits(),
        unrestricted=False,
        capital_allocation=Decimal("100000"),
        harness=AgentHarnessType.NOOP,
        model="fake",
        effort="low",
        role=AgentRole.WATCHER,
        strategy_tools=StrategyToolFilters(),
    )


class TestNoToolPath:
    async def test_returns_parsed_and_writes_row(self, tracking_store: TrackingStore) -> None:
        """Successful no-tool call: parsed model returned, agent_runs row completed."""
        harness = _FakeHarness(
            result=AgentResult(output="", exit_code=0, structured_output=_OutModel(value="ok"))
        )
        await tracking_store.create_session("s1", "test", "noop", "fake")
        result = await run_role_agent(
            spec=RoleRunSpec(
                role=AgentRole.OPTIMIZER,
                harness=harness,  # type: ignore[arg-type]
                user_prompt="ping",
                system_prompt="sys",
                output_model=_OutModel,
                timeout=10,
            ),
            session_id="s1",
            cycle_id=None,
            store=tracking_store,
            log=structlog.get_logger(),
            subagents=(),
            settings=make_settings(),
        )
        assert isinstance(result, RoleRunResult)
        assert result.parsed is not None
        assert result.parsed.value == "ok"
        run = await tracking_store.get_agent_run(result.run_id)
        assert run is not None
        assert run["status"] == "completed"
        assert run["result_json"] is not None
        assert run["agent_type"] == AgentRole.OPTIMIZER.value


class TestValidation:
    async def test_subagents_resolved_from_settings(self, tracking_store: TrackingStore) -> None:
        """When subagents is None and settings is set, specs are resolved
        from ``get_effective_subagents`` and forwarded to harness.run as a
        concrete Sequence (not None)."""
        harness = _FakeHarness(
            result=AgentResult(output="", exit_code=0, structured_output=_OutModel(value="x"))
        )
        await tracking_store.create_session("s1", "test", "noop", "fake")
        result = await run_role_agent(
            spec=RoleRunSpec(
                role=AgentRole.OPTIMIZER,
                harness=harness,  # type: ignore[arg-type]
                user_prompt="ping",
                system_prompt="sys",
                output_model=_OutModel,
                timeout=10,
            ),
            session_id="s1",
            cycle_id=None,
            settings=Settings(),
            store=tracking_store,
            log=structlog.get_logger(),
        )
        assert result.parsed is not None
        # Resolved to a concrete sequence (may be empty under default Settings,
        # but never the sentinel ``None`` that the validation rejects).
        assert harness.calls[0]["subagents"] is not None


class TestHarnessArgPropagation:
    async def test_tool_access_passed_through(self, tracking_store: TrackingStore) -> None:
        """Caller-supplied ``tool_access`` reaches ``harness.run`` unchanged."""
        harness = _FakeHarness(
            result=AgentResult(output="", exit_code=0, structured_output=_OutModel(value="ok"))
        )
        await tracking_store.create_session("s1", "test", "noop", "fake")
        await run_role_agent(
            spec=RoleRunSpec(
                role=AgentRole.OPS_MONITOR,
                harness=harness,  # type: ignore[arg-type]
                user_prompt="ping",
                system_prompt="sys",
                output_model=_OutModel,
                timeout=10,
                tool_access=ToolAccess.READ_ONLY,
            ),
            session_id="s1",
            cycle_id=None,
            store=tracking_store,
            log=structlog.get_logger(),
            subagents=(),
            settings=make_settings(),
        )
        assert harness.calls[0]["tool_access"] == ToolAccess.READ_ONLY

    async def test_extra_subagent_context_threaded_into_prepared_subagents(
        self, tracking_store: TrackingStore
    ) -> None:
        """``extra_subagent_context`` reaches ``prepared_subagents`` for tool callers.

        We can't observe the prepared prompts without registering a subagent,
        so this is a smoke test that the kwarg is accepted on the tool path
        and the call completes successfully.
        """
        harness = _FakeHarness(
            result=AgentResult(output="", exit_code=0, structured_output=_OutModel(value="ok"))
        )
        await tracking_store.create_session("s1", "test", "noop", "fake")
        result = await run_role_agent(
            spec=RoleRunSpec(
                role=AgentRole.OPS_MONITOR,
                harness=harness,  # type: ignore[arg-type]
                user_prompt="ping",
                system_prompt="sys",
                output_model=_OutModel,
                timeout=10,
            ),
            session_id="s1",
            cycle_id="c1",
            store=tracking_store,
            log=structlog.get_logger(),
            tools=RoleTools(
                run_context=_run_context(),
                registry=RunContextRegistry(),
                mcp_http_url=MCP_URL,
            ),
            settings=make_settings(),
            extra_subagent_context="Database schema: foo",
            subagents=(),
        )
        assert result.parsed is not None


class TestCancellation:
    async def test_cancelled_error_marks_cancelled_and_deregisters(
        self, tracking_store: TrackingStore
    ) -> None:
        """CancelledError from harness.run propagates; agent_runs is marked
        ``cancelled`` and the session token is deregistered."""
        registry = RunContextRegistry()
        harness = _FakeHarness(exc=asyncio.CancelledError())
        await tracking_store.create_session("s1", "test", "noop", "fake")
        from printer.support.utils import generate_id

        run_id = generate_id()
        with pytest.raises(asyncio.CancelledError):
            await run_role_agent(
                spec=RoleRunSpec(
                    role=AgentRole.WATCHER,
                    harness=harness,  # type: ignore[arg-type]
                    user_prompt="ping",
                    system_prompt="sys",
                    output_model=_OutModel,
                    timeout=10,
                ),
                session_id="s1",
                cycle_id="c1",
                store=tracking_store,
                log=structlog.get_logger(),
                tools=RoleTools(
                    run_context=_run_context(),
                    registry=registry,
                    mcp_http_url=MCP_URL,
                ),
                settings=make_settings(),
                subagents=(),
                run_id=run_id,
            )
        assert len(registry) == 0
        row = await tracking_store.get_agent_run(run_id)
        assert row is not None
        assert row["status"] == "cancelled"


class TestStructuredOutputHandling:
    async def test_isinstance_mismatch_marks_failed(self, tracking_store: TrackingStore) -> None:
        """Harness returns a different BaseModel subclass → parsed=None, status=failed."""
        harness = _FakeHarness(
            result=AgentResult(
                output="", exit_code=0, structured_output=_OtherModel(other="not the right type")
            )
        )
        await tracking_store.create_session("s1", "test", "noop", "fake")
        result = await run_role_agent(
            spec=RoleRunSpec(
                role=AgentRole.OPTIMIZER,
                harness=harness,  # type: ignore[arg-type]
                user_prompt="ping",
                system_prompt="sys",
                output_model=_OutModel,
                timeout=10,
            ),
            session_id="s1",
            cycle_id=None,
            store=tracking_store,
            log=structlog.get_logger(),
            subagents=(),
            settings=make_settings(),
        )
        assert result.parsed is None
        assert "No structured output" in (result.error or "")
        run = await tracking_store.get_agent_run(result.run_id)
        assert run is not None
        assert run["status"] == "failed"

    async def test_no_structured_output_marks_failed(self, tracking_store: TrackingStore) -> None:
        """Harness returns no structured_output → parsed=None, status=failed."""
        harness = _FakeHarness(result=AgentResult(output="text only", exit_code=0))
        await tracking_store.create_session("s1", "test", "noop", "fake")
        result = await run_role_agent(
            spec=RoleRunSpec(
                role=AgentRole.OPTIMIZER,
                harness=harness,  # type: ignore[arg-type]
                user_prompt="ping",
                system_prompt="sys",
                output_model=_OutModel,
                timeout=10,
            ),
            session_id="s1",
            cycle_id=None,
            store=tracking_store,
            log=structlog.get_logger(),
            subagents=(),
            settings=make_settings(),
        )
        assert result.parsed is None
        run = await tracking_store.get_agent_run(result.run_id)
        assert run is not None
        assert run["status"] == "failed"
        assert run["error"] == "No structured output produced"

    async def test_output_and_success_propagated_on_failure(
        self, tracking_store: TrackingStore
    ) -> None:
        """RoleRunResult.output and .success must reflect the harness's AgentResult —
        scripted's RunAgentResult depends on these for output_text + success."""
        harness = _FakeHarness(
            result=AgentResult(
                output="harness produced this text",
                exit_code=1,
                error="something went wrong",
            )
        )
        await tracking_store.create_session("s1", "test", "noop", "fake")
        result: RoleRunResult[BaseModel] = await run_role_agent(
            spec=RoleRunSpec(
                role=AgentRole.OPTIMIZER,
                harness=harness,  # type: ignore[arg-type]
                user_prompt="ping",
                system_prompt="sys",
                output_model=None,
                timeout=10,
            ),
            session_id="s1",
            cycle_id=None,
            store=tracking_store,
            log=structlog.get_logger(),
            subagents=(),
            settings=make_settings(),
        )
        assert result.output == "harness produced this text"
        assert result.success is False
        assert result.error == "something went wrong"
        assert result.parsed is None
        # The raw-text failure path must persist its cause too (m0077).
        run = await tracking_store.get_agent_run(result.run_id)
        assert run is not None
        assert run["status"] == "failed"
        assert run["error"] == "something went wrong"

    async def test_output_capture_allocated_only_with_output_model(
        self, tracking_store: TrackingStore
    ) -> None:
        """On the MCP path, role_run hands the harness an OutputCapture slot iff
        output_model is set. A raw-text run (output_model=None) must get None —
        otherwise submit-routing harnesses would force a hidden submit_output."""
        from printer.mcp.run_context import build_role_call_context

        await tracking_store.create_session("s1", "test", "noop", "fake")

        async def _run(harness: _FakeHarness, output_model: type[BaseModel] | None) -> None:
            run_context = build_role_call_context(
                cycle_id=None,
                session_id="s1",
                role=AgentRole.OPTIMIZER,
                harness_inst=harness,  # type: ignore[arg-type]
            )
            await run_role_agent(
                spec=RoleRunSpec(
                    role=AgentRole.OPTIMIZER,
                    harness=harness,  # type: ignore[arg-type]
                    user_prompt="ping",
                    system_prompt="sys",
                    output_model=output_model,
                    timeout=10,
                ),
                session_id="s1",
                cycle_id=None,
                store=tracking_store,
                log=structlog.get_logger(),
                tools=RoleTools(
                    run_context=run_context,
                    registry=RunContextRegistry(),
                    mcp_http_url="http://127.0.0.1:0/mcp",
                ),
                settings=make_settings(),
                subagents=(),
            )

        with_model = _FakeHarness(
            result=AgentResult(output="", exit_code=0, structured_output=_OutModel(value="x"))
        )
        await _run(with_model, _OutModel)
        assert with_model.calls[0]["output_capture"] is not None

        raw_text = _FakeHarness(result=AgentResult(output="raw", exit_code=0))
        await _run(raw_text, None)
        assert raw_text.calls[0]["output_capture"] is None


class TestTokenMetricsPersistence:
    async def test_metadata_persisted_to_agent_runs_row(
        self, tracking_store: TrackingStore
    ) -> None:
        """Harness metadata (input/output tokens, cost) populates agent_runs columns."""
        harness = _FakeHarness(
            result=AgentResult(
                output="",
                exit_code=0,
                structured_output=_OutModel(value="ok"),
                metadata={
                    "input_tokens": "1500",
                    "output_tokens": "300",
                    "cache_read_input_tokens": "200",
                    "cache_creation_input_tokens": "0",
                    "peak_context_tokens": "1800",
                    "cost_usd": "0.0123",
                },
            )
        )
        await tracking_store.create_session("s1", "test", "noop", "fake")
        result = await run_role_agent(
            spec=RoleRunSpec(
                role=AgentRole.OPTIMIZER,
                harness=harness,  # type: ignore[arg-type]
                user_prompt="ping",
                system_prompt="sys",
                output_model=_OutModel,
                timeout=10,
            ),
            session_id="s1",
            cycle_id=None,
            store=tracking_store,
            log=structlog.get_logger(),
            subagents=(),
            settings=make_settings(),
        )
        run = await tracking_store.get_agent_run(result.run_id)
        assert run is not None
        assert run["input_tokens"] == 1500
        assert run["output_tokens"] == 300
        assert run["cache_read_input_tokens"] == 200
        assert run["peak_context_tokens"] == 1800
        assert run["cost_usd"] == "0.0123"


_STREAMED = {
    "input_tokens": "9000",
    "output_tokens": "450",
    "cache_read_input_tokens": "8000",
    "cache_creation_input_tokens": "100",
    "peak_context_tokens": "9100",
    "cost_usd": "0.42",
}


class TestUsageSalvage:
    """Partial spend streamed into the UsageCapture survives every killed-run path."""

    async def _run(self, harness: _FakeHarness, store: TrackingStore, **kwargs: Any):
        await store.create_session("s1", "test", "noop", "fake")
        return await run_role_agent(
            spec=RoleRunSpec(
                role=AgentRole.DREAMER,
                harness=harness,  # type: ignore[arg-type]
                user_prompt="ping",
                system_prompt="sys",
                output_model=_OutModel,
                timeout=10,
            ),
            session_id="s1",
            cycle_id=None,
            store=store,
            log=structlog.get_logger(),
            subagents=(),
            settings=make_settings(),
            **kwargs,
        )

    async def test_timeout_result_falls_back_to_streamed_tally(
        self, tracking_store: TrackingStore
    ) -> None:
        """A hard-timeout AgentResult carries no metadata — the run row must
        still record the spend the harness streamed before it was killed."""
        harness = _FakeHarness(
            result=AgentResult(
                output="", exit_code=1, error="Agent timed out after 10s", error_type="timeout"
            ),
            streamed_usage=_STREAMED,
        )
        result = await self._run(harness, tracking_store)
        run = await tracking_store.get_agent_run(result.run_id)
        assert run is not None
        assert run["status"] == "failed"
        assert run["input_tokens"] == 9000
        assert run["cost_usd"] == "0.42"

    async def test_harness_raise_records_streamed_tally(
        self, tracking_store: TrackingStore
    ) -> None:
        harness = _FakeHarness(exc=OSError("connection reset"), streamed_usage=_STREAMED)
        result = await self._run(harness, tracking_store)
        run = await tracking_store.get_agent_run(result.run_id)
        assert run is not None
        assert run["status"] == "failed"
        assert run["output_tokens"] == 450
        assert run["cost_usd"] == "0.42"

    async def test_cancellation_records_streamed_tally(self, tracking_store: TrackingStore) -> None:
        """Shutdown cancellation stamps the run cancelled — with the spend."""
        harness = _FakeHarness(exc=asyncio.CancelledError(), streamed_usage=_STREAMED)
        with pytest.raises(asyncio.CancelledError):
            await self._run(harness, tracking_store)
        run = (await tracking_store.list_agent_runs(session_id="s1"))[0]
        assert run["status"] == "cancelled"
        assert run["input_tokens"] == 9000
        assert run["cost_usd"] == "0.42"

    async def test_token_free_failure_metadata_does_not_shadow_salvage(
        self, tracking_store: TrackingStore
    ) -> None:
        """Failure metadata carrying only base keys (model/duration) is not
        "final totals" — the streamed tally must still land."""
        harness = _FakeHarness(
            result=AgentResult(
                output="",
                exit_code=1,
                error="boom",
                error_type="runner",
                metadata={"model": "fake", "duration_ms": "100"},
            ),
            streamed_usage=_STREAMED,
        )
        result = await self._run(harness, tracking_store)
        run = await tracking_store.get_agent_run(result.run_id)
        assert run is not None
        assert run["input_tokens"] == 9000
        assert run["cost_usd"] == "0.42"

    async def test_final_result_metadata_wins_over_streamed_tally(
        self, tracking_store: TrackingStore
    ) -> None:
        """A completed run's authoritative totals beat the mid-run snapshot."""
        harness = _FakeHarness(
            result=AgentResult(
                output="",
                exit_code=0,
                structured_output=_OutModel(value="ok"),
                metadata={"input_tokens": "12000", "cost_usd": "0.99"},
            ),
            streamed_usage=_STREAMED,
        )
        result = await self._run(harness, tracking_store)
        run = await tracking_store.get_agent_run(result.run_id)
        assert run is not None
        assert run["input_tokens"] == 12000
        assert run["cost_usd"] == "0.99"


class TestExpectedAgentErrors:
    async def test_os_error_marks_failed(self, tracking_store: TrackingStore) -> None:
        """Harness raising OSError → parsed=None, error set, status=failed."""
        harness = _FakeHarness(exc=OSError("connection refused"))
        await tracking_store.create_session("s1", "test", "noop", "fake")
        result = await run_role_agent(
            spec=RoleRunSpec(
                role=AgentRole.OPTIMIZER,
                harness=harness,  # type: ignore[arg-type]
                user_prompt="ping",
                system_prompt="sys",
                output_model=_OutModel,
                timeout=10,
            ),
            session_id="s1",
            cycle_id=None,
            store=tracking_store,
            log=structlog.get_logger(),
            subagents=(),
            settings=make_settings(),
        )
        assert result.parsed is None
        assert "connection refused" in (result.error or "")
        run = await tracking_store.get_agent_run(result.run_id)
        assert run is not None
        assert run["status"] == "failed"
        assert "connection refused" in (run["error"] or "")

    @pytest.mark.parametrize(
        "harness",
        [
            # The real deploy-window race: the claude_agent_sdk harness catches its
            # own "No MCP tools available" error and *returns* a failed AgentResult,
            # so the run hits the output_model branch, not EXPECTED_AGENT_ERRORS.
            _FakeHarness(result=AgentResult(output="", exit_code=1)),
            # A harness that raises instead (EXPECTED_AGENT_ERRORS path).
            _FakeHarness(exc=RuntimeError("No MCP tools available")),
        ],
        ids=["returned_failure", "raised_error"],
    )
    async def test_failure_during_shutdown_marks_cancelled(
        self, tracking_store: TrackingStore, harness: _FakeHarness
    ) -> None:
        """A sleep-agent failure while shutdown is set is recorded cancelled, not failed —
        the run is abandoned and re-executed on resume, so it's a benign interruption."""
        shutdown = asyncio.Event()
        shutdown.set()
        await tracking_store.create_session("s1", "test", "noop", "fake")
        result = await run_role_agent(
            spec=RoleRunSpec(
                role=AgentRole.LIGHT_DREAMER,
                harness=harness,  # type: ignore[arg-type]
                user_prompt="ping",
                system_prompt="sys",
                output_model=_OutModel,
                timeout=10,
            ),
            session_id="s1",
            cycle_id=None,
            store=tracking_store,
            log=structlog.get_logger(),
            subagents=(),
            stop_requested=shutdown,
            settings=make_settings(),
        )
        assert result.parsed is None
        assert result.success is False
        run = await tracking_store.get_agent_run(result.run_id)
        assert run is not None
        assert run["status"] == "cancelled"


class TestSessionTokenLifecycle:
    async def test_token_registered_and_deregistered_on_success(
        self, tracking_store: TrackingStore
    ) -> None:
        """Helper registers the session for the harness call and deregisters on exit."""
        registry = RunContextRegistry()
        observed: list[int] = []

        original_run = _FakeHarness.run

        async def spy_run(self: _FakeHarness, *args: Any, **kwargs: Any) -> AgentResult:
            # Snapshot how many sessions exist mid-call.
            observed.append(len(registry))
            return await original_run(self, *args, **kwargs)

        harness = _FakeHarness(
            result=AgentResult(output="", exit_code=0, structured_output=_OutModel(value="ok"))
        )
        harness.run = spy_run.__get__(harness, _FakeHarness)  # type: ignore[method-assign]

        await tracking_store.create_session("s1", "test", "noop", "fake")
        await run_role_agent(
            spec=RoleRunSpec(
                role=AgentRole.WATCHER,
                harness=harness,  # type: ignore[arg-type]
                user_prompt="ping",
                system_prompt="sys",
                output_model=_OutModel,
                timeout=10,
            ),
            session_id="s1",
            cycle_id="c1",
            store=tracking_store,
            log=structlog.get_logger(),
            tools=RoleTools(
                run_context=_run_context(),
                registry=registry,
                mcp_http_url=MCP_URL,
            ),
            settings=make_settings(),
            subagents=(),
        )
        assert observed == [1], "exactly one session should be registered during the call"
        assert len(registry) == 0, "all session tokens should be deregistered on exit"

    async def test_token_deregistered_on_harness_error(self, tracking_store: TrackingStore) -> None:
        """Harness raising EXPECTED_AGENT_ERRORS still triggers token cleanup."""
        registry = RunContextRegistry()
        harness = _FakeHarness(exc=OSError("conn refused"))
        await tracking_store.create_session("s1", "test", "noop", "fake")
        await run_role_agent(
            spec=RoleRunSpec(
                role=AgentRole.WATCHER,
                harness=harness,  # type: ignore[arg-type]
                user_prompt="ping",
                system_prompt="sys",
                output_model=_OutModel,
                timeout=10,
            ),
            session_id="s1",
            cycle_id="c1",
            store=tracking_store,
            log=structlog.get_logger(),
            tools=RoleTools(
                run_context=_run_context(),
                registry=registry,
                mcp_http_url=MCP_URL,
            ),
            settings=make_settings(),
            subagents=(),
        )
        assert len(registry) == 0

    async def test_token_deregistered_on_unexpected_error(
        self, tracking_store: TrackingStore
    ) -> None:
        """Harness raising a non-EXPECTED error propagates but still cleans up."""
        registry = RunContextRegistry()
        harness = _FakeHarness(exc=ValueError("boom"))
        await tracking_store.create_session("s1", "test", "noop", "fake")
        with pytest.raises(ValueError, match="boom"):
            await run_role_agent(
                spec=RoleRunSpec(
                    role=AgentRole.WATCHER,
                    harness=harness,  # type: ignore[arg-type]
                    user_prompt="ping",
                    system_prompt="sys",
                    output_model=_OutModel,
                    timeout=10,
                ),
                session_id="s1",
                cycle_id="c1",
                store=tracking_store,
                log=structlog.get_logger(),
                tools=RoleTools(
                    run_context=_run_context(),
                    registry=registry,
                    mcp_http_url=MCP_URL,
                ),
                settings=make_settings(),
                subagents=(),
            )
        assert len(registry) == 0


class TestRunIdPreallocation:
    async def test_caller_supplied_run_id_used(self, tracking_store: TrackingStore) -> None:
        """When the caller pre-allocates run_id, the agent_runs row uses it."""
        harness = _FakeHarness(
            result=AgentResult(output="", exit_code=0, structured_output=_OutModel(value="ok"))
        )
        await tracking_store.create_session("s1", "test", "noop", "fake")
        from printer.support.utils import generate_id

        pre_id = generate_id()
        result = await run_role_agent(
            spec=RoleRunSpec(
                role=AgentRole.OPTIMIZER,
                harness=harness,  # type: ignore[arg-type]
                user_prompt="ping",
                system_prompt="sys",
                output_model=_OutModel,
                timeout=10,
            ),
            session_id="s1",
            cycle_id=None,
            store=tracking_store,
            log=structlog.get_logger(),
            run_id=pre_id,
            subagents=(),
            settings=make_settings(),
        )
        assert result.run_id == pre_id
        run = await tracking_store.get_agent_run(pre_id)
        assert run is not None


class TestExposedToolsPersistence:
    """``_run_context_scope`` writes ``agent_runs.exposed_tools`` immediately after
    registration so the /runs dashboard surfaces a per-run audit of MCP tool
    exposure even for live-running rows."""

    async def test_no_mcp_path_records_empty_list(self, tracking_store: TrackingStore) -> None:
        """Advisor/optimizer-style runs (no run_context) record an empty list to
        distinguish "MCP-less" from "not captured" (NULL)."""
        import json as _json

        harness = _FakeHarness(
            result=AgentResult(output="", exit_code=0, structured_output=_OutModel(value="ok"))
        )
        await tracking_store.create_session("s1", "test", "noop", "fake")
        result = await run_role_agent(
            spec=RoleRunSpec(
                role=AgentRole.OPTIMIZER,
                harness=harness,  # type: ignore[arg-type]
                user_prompt="ping",
                system_prompt="sys",
                output_model=_OutModel,
                timeout=10,
            ),
            session_id="s1",
            cycle_id=None,
            store=tracking_store,
            log=structlog.get_logger(),
            subagents=(),
            settings=make_settings(),
        )
        run = await tracking_store.get_agent_run(result.run_id)
        assert run is not None
        # Empty list means "MCP-less run", not NULL (which would mean "not captured").
        assert run.get("exposed_tools") == _json.dumps([])
        # No registered bearer → no notice board.
        assert harness.calls[0]["notices"] is None

    async def test_mcp_path_records_visible_tool_names(self, tracking_store: TrackingStore) -> None:
        """The MCP branch must persist a non-empty sorted JSON list of tool names
        reflecting what the bound session actually saw."""
        import json as _json

        from printer.support.types import MarketType
        from tests.helpers import make_populated_registry

        settings = make_settings()
        registry = await make_populated_registry(settings=settings, store=tracking_store)

        harness = _FakeHarness(
            result=AgentResult(output="", exit_code=0, structured_output=_OutModel(value="ok"))
        )
        await tracking_store.create_session("s1", "test", "noop", "fake")
        run_context = AgentRunContext(
            cycle_id="c1",
            session_id="s1",
            strategy_name="test",
            read_only=False,
            risk_overrides=RiskLimits(),
            unrestricted=False,
            capital_allocation=Decimal("100000"),
            harness=AgentHarnessType.NOOP,
            model="fake",
            effort="low",
            market_types=frozenset({MarketType.STOCKS}),
            role=AgentRole.AGENT,
            strategy_tools=StrategyToolFilters(),
        )
        result = await run_role_agent(
            spec=RoleRunSpec(
                role=AgentRole.AGENT,
                harness=harness,  # type: ignore[arg-type]
                user_prompt="ping",
                system_prompt="sys",
                output_model=_OutModel,
                timeout=10,
            ),
            session_id="s1",
            cycle_id="c1",
            store=tracking_store,
            log=structlog.get_logger(),
            tools=RoleTools(
                run_context=run_context,
                registry=registry,
                mcp_http_url=MCP_URL,
            ),
            settings=settings,
            subagents=(),
        )
        run = await tracking_store.get_agent_run(result.run_id)
        assert run is not None
        raw = run.get("exposed_tools")
        assert raw is not None, "MCP path must persist exposed_tools, not leave NULL"
        names = _json.loads(raw)
        assert isinstance(names, list)
        assert names == sorted(names), "exposed_tools must be sorted"
        assert len(names) > 0, "stocks-market session should see at least one tool"
        # A stocks-AGENT session must include core common tools.
        assert "save_note" in names
        # The registered bearer's notice board reaches the harness — with the
        # helper-set warn deadline, and never armed for the stream interrupt
        # (role runs stay boundary-delivery-only; interrupting their single
        # turn can't be repaid within short budgets).
        board = harness.calls[0]["notices"]
        assert board is not None
        assert board.soft_deadline is not None
        assert not board.arm_stream_interrupt


def _completion_harness(kind: AgentHarnessType, delay: float = 0.02) -> _FakeHarness:
    return _FakeHarness(harness_type=kind, completion_text="relevant", completion_delay=delay)


async def _tracked_completion(
    store: TrackingStore,
    harness: _FakeHarness,
    pool: CompletionPool,
    *,
    timeout: float = 5.0,
) -> str | None:
    return await run_tracked_completion(
        store=store,
        harness=harness,
        role=AgentRole.SUMMARIZE,
        run_context=_run_context(),
        prompt="classify this",
        timeout=timeout,
        stored_prompt="test",
        log=structlog.get_logger(),
        fail_log="summarize_failed",
        pool=pool,
        settings=make_settings(),
    )


class TestTrackedCompletionPool:
    """The completion ceiling: a burst of subprocess completions runs at most the
    pool's size at once, so it can't exhaust memory."""

    async def test_subprocess_harness_is_bounded(self, tracking_store: TrackingStore) -> None:
        pool = CompletionPool(2)
        harness = _completion_harness(AgentHarnessType.CLAUDE_AGENT_SDK)
        await asyncio.gather(
            *(_tracked_completion(tracking_store, harness, pool) for _ in range(8))
        )
        assert harness.peak == 2

    async def test_in_process_harness_skips_the_pool(self, tracking_store: TrackingStore) -> None:
        """custom_openai completions are plain HTTP — queueing them buys nothing."""
        pool = CompletionPool(2)
        harness = _completion_harness(AgentHarnessType.CUSTOM_OPENAI)
        harness.completion_gate = asyncio.Event()
        tasks = [
            asyncio.create_task(_tracked_completion(tracking_store, harness, pool))
            for _ in range(8)
        ]
        try:
            # Gated, not raced: every completion parks on the gate, so all
            # eight must be live at once unless the pool wrongly queued them —
            # in which case this wait times out loudly.
            async with asyncio.timeout(5):
                while harness.live < 8:
                    await asyncio.sleep(0.005)
        finally:
            # Release and drain even on the timeout path — the tasks must not
            # outlive the test. Task errors resurface below.
            harness.completion_gate.set()
            results = await asyncio.gather(*tasks, return_exceptions=True)
        for r in results:
            if isinstance(r, BaseException):
                raise r
        assert harness.peak == 8

    async def test_queue_time_comes_out_of_the_caller_budget(
        self, tracking_store: TrackingStore
    ) -> None:
        """Total wall clock stays bounded by *timeout*, queueing included."""
        pool = CompletionPool(1)
        harness = _completion_harness(AgentHarnessType.CLAUDE_AGENT_SDK, delay=0.05)
        await asyncio.gather(
            *(_tracked_completion(tracking_store, harness, pool) for _ in range(3))
        )
        assert harness.timeouts[0] == pytest.approx(5.0, abs=0.05)
        # Later callers queued behind the first, so they get strictly less.
        assert harness.timeouts[-1] < harness.timeouts[0]

    async def test_exhausted_pool_fails_open(self, tracking_store: TrackingStore) -> None:
        """No slot in time reads the same as a completion that timed out: None."""
        pool = CompletionPool(1)
        harness = _completion_harness(AgentHarnessType.CLAUDE_AGENT_SDK, delay=1.0)
        hog = asyncio.create_task(_tracked_completion(tracking_store, harness, pool))
        await asyncio.sleep(0.02)
        result = await _tracked_completion(tracking_store, harness, pool, timeout=0.05)
        assert result is None
        hog.cancel()
        await asyncio.gather(hog, return_exceptions=True)
        [failed] = [r for r in await tracking_store.list_agent_runs() if r["status"] == "failed"]
        assert (failed["error"] or "").startswith("No completion slot came free")


class TestTrackedCompletionFailure:
    """A completion that gets no answer is recorded failed with its reason, and
    the caller still fails open."""

    @pytest.mark.parametrize(
        ("exc", "stored", "traceback"),
        [
            (RuntimeError("You've hit your weekly limit"), "You've hit your weekly limit", False),
            (TimeoutError(), "TimeoutError", False),
            # Anything outside the expected agent errors is a bug: keep its traceback.
            (ValueError("bad shape"), "bad shape", True),
        ],
    )
    async def test_failed_completion_records_its_reason(
        self, tracking_store: TrackingStore, exc: Exception, stored: str, traceback: bool
    ) -> None:
        harness = _FakeHarness(completion_exc=exc)
        with structlog.testing.capture_logs() as captured:
            assert await _tracked_completion(tracking_store, harness, CompletionPool(2)) is None

        [run] = await tracking_store.list_agent_runs(limit=1)
        assert (run["status"], run["error"]) == ("failed", stored)
        [logged] = [e for e in captured if e["event"] == "summarize_failed"]
        assert (logged["error"], logged["exc_info"]) == (stored, traceback)

    async def test_cancellation_propagates_and_marks_the_run_cancelled(
        self, tracking_store: TrackingStore
    ) -> None:
        harness = _FakeHarness()
        harness.completion_gate = asyncio.Event()
        task = asyncio.create_task(_tracked_completion(tracking_store, harness, CompletionPool(2)))
        async with asyncio.timeout(5):
            while harness.live < 1:
                await asyncio.sleep(0.005)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        [run] = await tracking_store.list_agent_runs(limit=1)
        assert run["status"] == "cancelled"

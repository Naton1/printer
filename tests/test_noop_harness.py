"""Tests for the NoOp agent harness."""

from unittest.mock import AsyncMock

from printer.agents.sleep.watcher_spec import WatcherCheckResult
from printer.harnesses.base import AgentResult
from printer.harnesses.models import CycleReport
from printer.harnesses.noop import NoOpHarness
from tests.helpers import UNCONFINED


class TestNoOpHarness:
    def test_default_model(self) -> None:
        harness = NoOpHarness()
        assert harness.model == "noop"

    def test_harness_type(self) -> None:
        from printer.support.types import AgentHarnessType

        harness = NoOpHarness()
        assert harness.harness_type == AgentHarnessType.NOOP

    def test_custom_model(self) -> None:
        harness = NoOpHarness(model="test-model")
        assert harness.model == "test-model"

    async def test_returns_agent_result(self) -> None:
        harness = NoOpHarness()
        result = await harness.run(
            "test prompt", {}, "sess-1", output=AsyncMock(), spawn=UNCONFINED
        )
        assert isinstance(result, AgentResult)
        assert result.exit_code == 0
        assert result.exited_clean
        assert result.output == "No-op cycle — no trades placed."

    async def test_metadata(self) -> None:
        harness = NoOpHarness(model="custom")
        result = await harness.run("prompt", {}, "sess-1", output=AsyncMock(), spawn=UNCONFINED)
        assert result.metadata == {"model": "custom"}

    async def test_no_output_model_runs_raw_text(self) -> None:
        harness = NoOpHarness()
        result = await harness.run("prompt", {}, "sess-1", output=AsyncMock(), spawn=UNCONFINED)
        assert result.structured_output is None
        assert result.output

    async def test_cycle_report_model(self) -> None:
        harness = NoOpHarness()
        result = await harness.run(
            "prompt", {}, "sess-1", output=AsyncMock(), output_model=CycleReport, spawn=UNCONFINED
        )
        assert isinstance(result.structured_output, CycleReport)
        assert result.structured_output.wait_seconds == 900

    async def test_alternate_output_model_returns_none(self) -> None:
        """When output_model is not CycleReport, NoOp returns None — callers
        treat that as 'no structured output' rather than getting an instance
        with missing required fields."""
        harness = NoOpHarness()
        result = await harness.run(
            "prompt",
            {},
            "sess-1",
            output=AsyncMock(),
            output_model=WatcherCheckResult,
            spawn=UNCONFINED,
        )
        assert result.structured_output is None

    async def test_output_sink_receives_block_and_text(self) -> None:
        harness = NoOpHarness()
        sink = AsyncMock()
        await harness.run("prompt", {}, "sess-1", output=sink, spawn=UNCONFINED)
        from unittest.mock import call

        from printer.tracking.models import SummaryEvent, TextEvent

        assert sink.emit.await_args_list == [
            call(TextEvent(content="No-op cycle — no trades placed.")),
            call(SummaryEvent(content="noop | duration: 0s")),
        ]

    async def test_complete_returns_empty_string(self) -> None:
        harness = NoOpHarness()
        result = await harness.complete("summarize this", spawn=UNCONFINED)
        assert result.text == ""

    async def test_complete_accepts_timeout(self) -> None:
        harness = NoOpHarness()
        result = await harness.complete("prompt", timeout=10, spawn=UNCONFINED)
        assert result.text == ""

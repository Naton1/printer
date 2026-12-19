"""Integration test — full orchestrator cycle with NoOpHarness + real store."""

import asyncio
from unittest.mock import patch

from printer.config import RiskLimits, Settings
from printer.core.cycle import run_cycle
from printer.core.strategy import Strategy
from printer.harnesses.models import CycleReport
from printer.harnesses.noop import NoOpHarness
from printer.mcp.run_context import RunContextRegistry
from printer.tracking.models import CycleStatus
from printer.tracking.store import TrackingStore
from tests.helpers import TEST_MCP_URL as _TEST_MCP_URL
from tests.helpers import live_output, make_arrival, mock_alpaca_client, mock_session_brokers


class TestRunCycleIntegration:
    """End-to-end test: orchestrator → NoOpHarness → TrackingStore."""

    async def test_full_cycle_creates_cycle_and_snapshots(
        self, tracking_store: TrackingStore
    ) -> None:
        settings = Settings()
        strategy = Strategy(
            name="test-noop",
            strategy="Buy the dip on tech stocks",
            harness="noop",
            model="noop",
        )

        with patch("printer.brokers.AlpacaBroker", return_value=mock_alpaca_client()):
            outcome = await run_cycle(
                strategy,
                settings,
                tracking_store,
                RunContextRegistry(),
                _TEST_MCP_URL,
                session_id="test-session",
                arrival=make_arrival(),
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
                harness=NoOpHarness(),
                stop_requested=asyncio.Event(),
            )
            result = outcome.result

        # Agent should succeed
        assert result.exited_clean
        assert result.exit_code == 0
        assert result.output != ""

        # Structured output should be a CycleReport
        assert isinstance(result.structured_output, CycleReport)
        assert (
            result.structured_output.wait_seconds is not None
            and result.structured_output.wait_seconds > 0
        )

        # Run should be tracked in the store
        cycles = await tracking_store.list_cycles(strategy_name="test-noop")
        assert len(cycles) == 1
        cycle = cycles[0]
        assert cycle.status == CycleStatus.COMPLETED
        assert cycle.harness == "noop"
        assert cycle.strategy_name == "test-noop"
        assert cycle.prompt != ""

        assert outcome.cycle_id == cycle.id

        # Portfolio snapshot should exist (virtual equity, not whole-account)
        snapshots = await tracking_store.get_portfolio_snapshots(cycle_id=cycle.id)
        assert len(snapshots) == 1

        # Live output should be captured
        assert await live_output(tracking_store, cycle.id) != ""

    async def test_risk_limits_in_config_snapshot(self, tracking_store: TrackingStore) -> None:
        """Verify risk limits are stored in the cycle config snapshot."""
        settings = Settings(
            risk=RiskLimits(allowed_symbols=["AAPL", "MSFT"]),
        )
        strategy = Strategy(
            name="test-noop",
            strategy="Buy AAPL only",
            harness="noop",
            model="noop",
            risk=RiskLimits(blocked_symbols=["GME"]),
        )

        with patch("printer.brokers.AlpacaBroker", return_value=mock_alpaca_client()):
            await run_cycle(
                strategy,
                settings,
                tracking_store,
                RunContextRegistry(),
                _TEST_MCP_URL,
                session_id="test-session",
                arrival=make_arrival(),
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
                harness=NoOpHarness(),
                stop_requested=asyncio.Event(),
            )

        cycles = await tracking_store.list_cycles(strategy_name="test-noop")
        config = cycles[0].config_snapshot
        # Strategy risk overrides should be merged into effective limits
        assert "GME" in config["risk_limits"]["blocked_symbols"]
        assert "AAPL" in config["risk_limits"]["allowed_symbols"]

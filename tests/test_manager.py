"""Tests for StrategyManager."""

import asyncio
import contextlib
import functools
import itertools
import os
import re
import sqlite3
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Mapping, MutableMapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NamedTuple, cast
from unittest.mock import AsyncMock, Mock, patch

import httpx
import pytest
import structlog
import structlog.testing
import yaml
from pydantic import SecretStr

from printer.brokers.alpaca.broker import AlpacaBroker
from printer.brokers.alpaca.client import AlpacaAPIError
from printer.brokers.kalshi.broker import KalshiBroker
from printer.brokers.kalshi.client import KalshiAPIError, order_from_v2_receipt
from printer.brokers.names import BrokerName
from printer.config import PortfolioRiskLimits, Settings
from printer.core.ledger_check import verify_session_ledger
from printer.core.manager import LiquidationResult, StartRefusedError, StrategyManager
from printer.core.ops_schedule import OPS_MIN_WAIT, OPS_RETRY_BACKOFF
from printer.core.reconciliation import ReconciliationError, run_reconciliation
from printer.core.services import SessionServices
from printer.core.virtual_book import BrokerOrderInfo
from printer.harnesses.custom.openai_auth import AuthStatus
from printer.support.alerts import AlertEvent, AlertManager
from printer.support.paths import PROJECT_ROOT
from printer.support.proc_memory import MemorySample
from printer.support.types import AgentHarnessType, AgentRole, MarketType, TradingMode
from printer.support.utils import ZERO, dec_str
from printer.tracking.models import (
    AgentRunStatus,
    LifecycleEvent,
    OrderLog,
    Session,
    SessionStatus,
    StopReason,
)
from printer.tracking.store import TrackingStore
from printer.trading.models import (
    TERMINAL_ORDER_STATUSES,
    BrokerPosition,
    Order,
    OrderRequest,
    OrderSide,
    OrderStatus,
    OrderType,
    Position,
    TimeInForce,
)
from printer.trading.prediction import (
    ContractOrder,
    ContractOrderRequest,
    ContractOrderStatus,
    ContractPosition,
    ContractSide,
    parse_vbook_symbol,
    vbook_symbol,
)
from tests.agent_fakes import FakeOpenAIAuth
from tests.helpers import (
    AlpacaOrders,
    KalshiRoutes,
    ManualClock,
    alpaca_broker_over,
    alpaca_receipt,
    close_receipt,
    confined_settings,
    create_test_cycle,
    fake_loop,
    kalshi_broker_over,
    kalshi_test_pem,
    make_kalshi_settings,
    make_settings,
    mock_response,
    place_vertical,
    seed_bought,
    seed_ops_attempt,
    seed_position,
    seed_session,
    seed_stopped_session,
    start_then_stop,
)


@pytest.fixture()
def settings():
    """Minimal Settings for testing (will not be used for real Alpaca calls)."""
    return make_settings()


def _signed_in(settings: Settings) -> Settings:
    """*settings* with a Claude sign-in (an API key), so a fresh start isn't refused."""
    return settings.model_copy(update={"anthropic_api_key": SecretStr("sk")})


def _make_manager(
    settings: Settings,
    store: TrackingStore,
    *,
    refused_keys: Mapping[BrokerName, str] | None = None,
    alpaca: AlpacaBroker | None = None,
) -> StrategyManager:
    from printer.mcp.run_context import RunContextRegistry
    from tests.helpers import mock_alpaca_client, mock_kalshi_client, mock_mcp_host

    manager = StrategyManager(
        settings, store, credentials={}, clear_refs_fd=None, refused_keys=refused_keys or {}
    )
    manager.configure_mcp(
        RunContextRegistry(),
        "http://test-mcp",
        host=mock_mcp_host(alpaca=alpaca or mock_alpaca_client(), kalshi=mock_kalshi_client()),
    )
    return manager


async def _boot(manager: StrategyManager, store: TrackingStore) -> Mock:
    """Sweep and auto-resume as the dashboard's lifespan does; returns the alerts mock."""
    from printer.dashboard.web import _auto_resume, _sweep_on_boot

    ids = await _sweep_on_boot(store, Mock(spec=AlertManager))
    manager.alert_manager = alerts = Mock(spec=AlertManager)
    await _auto_resume(manager, store, ids)
    return alerts


# Every compose file in the repo (not a local override, which is partial): each one
# runs the server under the same limits.
_COMPOSE_FILES = sorted(
    p.name for p in PROJECT_ROOT.glob("docker-compose*.yml") if not p.name.endswith(".override.yml")
)


class TestFeedStreamAlerts:
    def test_news_source_monitor_sends_to_the_managers_alert_manager(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        manager = _make_manager(settings, tracking_store)
        assert manager.feed_streams._news_source_monitor._alerts is manager.alert_manager


class TestStartStrategy:
    async def test_start_creates_session(self, settings: Settings, tracking_store: TrackingStore):
        manager = _make_manager(settings, tracking_store)
        # Mock _run_strategy_loop to just return immediately
        with patch("printer.core.manager.run_strategy_loop", new_callable=AsyncMock) as mock_loop:
            session_id = await manager.start_strategy("noop")
            assert session_id
            # Verify the task was created and the loop was called
            assert mock_loop.called
            # Session should exist in the store
            session = await tracking_store.get_session(session_id)
            assert session is not None
            assert session.strategy_name == "noop"

    async def test_refuses_a_copy_that_kept_the_originals_name(
        self, settings: Settings, tracking_store: TrackingStore, tmp_path: Path
    ):
        """Sessions are stored and resumed by `name:`: started, this copy would run
        $777 now and the original's $5,000 after the next restart."""
        strategies_dir = tmp_path / "strategies"
        strategies_dir.mkdir()
        body = "name: original\nharness: noop\nstrategy: x\ncapital_allocation:"
        (strategies_dir / "original.yml").write_text(f"{body} 5000\n")
        (strategies_dir / "copy.yml").write_text(f"{body} 777\n")
        manager = _make_manager(settings, tracking_store)
        with (
            patch("printer.core.strategy._strategies_dir", return_value=strategies_dir),
            patch("printer.core.manager.run_strategy_loop", new_callable=AsyncMock),
            pytest.raises(ValueError, match=r"copy\.yml' has name 'original'"),
        ):
            await manager.start_strategy("copy")
        assert await tracking_store.get_active_session_ids() == []

    async def test_start_already_running_raises(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        manager = _make_manager(settings, tracking_store)
        with patch("printer.core.manager.run_strategy_loop", new_callable=AsyncMock):
            await manager.start_strategy("noop")
            with pytest.raises(ValueError, match="already running"):
                await manager.start_strategy("noop")

    async def test_concurrent_start_rejects_second(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        """Two concurrent start_strategy calls for the same name — second should fail."""
        manager = _make_manager(settings, tracking_store)

        started = asyncio.Event()

        async def _slow_loop(*args, **kwargs):
            started.set()
            shutdown = args[2]
            await shutdown.wait()

        with patch("printer.core.manager.run_strategy_loop", side_effect=_slow_loop):
            # Launch two starts concurrently
            task1 = asyncio.create_task(manager.start_strategy("noop"))
            task2 = asyncio.create_task(manager.start_strategy("noop"))

            results = await asyncio.gather(task1, task2, return_exceptions=True)

        # Exactly one should succeed, one should raise ValueError
        successes = [r for r in results if isinstance(r, str)]
        errors = [r for r in results if isinstance(r, ValueError)]
        assert len(successes) == 1
        assert len(errors) == 1
        assert "already running" in str(errors[0])

    async def test_start_nonexistent_strategy_raises(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        manager = _make_manager(settings, tracking_store)
        with pytest.raises(FileNotFoundError):
            await manager.start_strategy("nonexistent_strategy_xyz")


class TestBrokerCredentialValidation:
    async def test_kalshi_strategy_without_kalshi_creds_raises(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        """Starting a Kalshi strategy without Kalshi credentials should raise, on the demo
        exchange, which needs them."""
        demo = settings.model_copy(update={"kalshi_paper_venue": "demo"})
        manager = _make_manager(demo, tracking_store)
        with pytest.raises(ValueError, match="Kalshi credentials"):
            await manager.start_strategy("example-prediction-trader")

    async def test_kalshi_strategy_with_kalshi_creds_succeeds(self, tracking_store: TrackingStore):
        """Starting a Kalshi strategy with Kalshi credentials should work."""
        from tests.helpers import make_kalshi_settings

        kalshi_settings = make_kalshi_settings()
        manager = _make_manager(_signed_in(kalshi_settings), tracking_store)
        with patch("printer.core.manager.run_strategy_loop", new_callable=AsyncMock):
            session_id = await manager.start_strategy("example-prediction-trader")
            assert session_id

    async def test_alpaca_strategy_without_alpaca_creds_raises(self, tracking_store: TrackingStore):
        """Starting an Alpaca strategy without Alpaca credentials should raise."""
        from tests.helpers import make_kalshi_settings

        kalshi_only = make_kalshi_settings()
        manager = _make_manager(kalshi_only, tracking_store)
        with pytest.raises(ValueError, match="Alpaca credentials"):
            await manager.start_strategy("noop")

    async def test_crypto_strategy_without_alpaca_creds_raises(self, tracking_store: TrackingStore):
        """Starting a crypto strategy without Alpaca credentials should raise."""
        from tests.helpers import make_kalshi_settings

        kalshi_only = make_kalshi_settings()
        manager = _make_manager(kalshi_only, tracking_store)
        with pytest.raises(ValueError, match="Alpaca credentials for crypto"):
            await manager.start_strategy("example-crypto-trader")

    async def test_crypto_strategy_with_alpaca_creds_succeeds(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        """Starting a crypto strategy with Alpaca credentials should work."""
        manager = _make_manager(_signed_in(settings), tracking_store)
        with patch("printer.core.manager.run_strategy_loop", new_callable=AsyncMock):
            session_id = await manager.start_strategy("example-crypto-trader")
            assert session_id


_REFUSED_ALPACA = {
    BrokerName.ALPACA: (
        'Alpaca API error 401: {"message": "unauthorized."}\nAlpaca refused these keys.'
    )
}


class TestRefusedKeys:
    """Keys the broker refused at startup refuse a fresh start on that broker, with the
    broker's answer; a resume runs as before, so a broker that answers 401 by mistake at
    a deploy can't strand a live session."""

    async def test_a_fresh_start_on_that_broker_is_refused_with_the_answer(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        manager = _make_manager(settings, tracking_store, refused_keys=_REFUSED_ALPACA)
        with pytest.raises(StartRefusedError) as refused:
            await manager.start_strategy("noop")
        assert str(refused.value) == (
            "Strategy 'noop' can't start. Alpaca API error 401: "
            '{"message": "unauthorized."} Alpaca refused these keys. Fix them in .env, then '
            "restart Printer."
        )
        assert await tracking_store.count_sessions() == 0

    async def test_a_resume_and_another_brokers_refusal_still_run(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        await tracking_store.create_session("s1", "noop", "noop", "")
        await tracking_store.complete_session("s1", SessionStatus.STOPPED)
        resuming = _make_manager(settings, tracking_store, refused_keys=_REFUSED_ALPACA)
        with patch("printer.core.manager.resume_strategy_loop", new_callable=AsyncMock):
            assert await resuming.resume_session("s1") == "s1"
        await resuming.force_stop_all()

        starting = _make_manager(
            settings, tracking_store, refused_keys={BrokerName.KALSHI: "HTTP 401: refused"}
        )
        with patch("printer.core.manager.run_strategy_loop", new_callable=AsyncMock):
            assert await starting.start_strategy("noop")
        await starting.force_stop_all()


class TestSignInRequired:
    """A fresh start needs its agent's harness signed in; a resume runs as before, so a
    boot never strands a session on a sign-in that has gone missing."""

    async def test_a_fresh_start_is_refused_without_one(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        # Confined, as in the container: no Claude Code login to fall back on.
        settings.enable_agent_sandbox()
        manager = _make_manager(settings, tracking_store)
        with pytest.raises(StartRefusedError) as refused:
            await manager.start_strategy("example-crypto-trader")
        assert str(refused.value) == (
            "Strategy 'example-crypto-trader' can't start. Needs a sign-in for Claude "
            "(claude_agent_sdk): set ANTHROPIC_API_KEY in .env, or run uv run printer setup "
            "for a Claude subscription, then restart Printer."
        )
        assert manager.list_active() == []
        assert await tracking_store.count_sessions() == 0

    async def test_unconfined_claude_starts_on_the_cli_login(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        """A dev run keeps the operator's HOME, so Claude Code's own login may sign it
        in: with no answer from the CLI, this process can't tell, so it doesn't refuse."""
        manager = _make_manager(settings, tracking_store)
        with patch("printer.core.manager.run_strategy_loop", new_callable=AsyncMock):
            assert await manager.start_strategy("example-crypto-trader")
        await manager.force_stop_all()

    async def test_unconfined_claude_is_refused_on_a_fresh_no_from_the_cli(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        """The CLI says Claude Code isn't signed in. A refusal asks it again rather
        than trust a cached no, so a login made a moment ago is seen."""
        manager = _make_manager(settings, tracking_store)
        ask = AsyncMock(side_effect=[False, False, True])
        with (
            patch.object(manager.claude_code, "_ask", ask),
            patch("printer.core.manager.run_strategy_loop", new_callable=AsyncMock),
        ):
            assert (await manager.model_sign_ins()).get(AgentHarnessType.CLAUDE_AGENT_SDK) is None
            with pytest.raises(StartRefusedError) as refused:
                await manager.start_strategy("example-crypto-trader")
            assert str(refused.value) == (
                "Strategy 'example-crypto-trader' can't start. Needs a sign-in for Claude "
                "(claude_agent_sdk): set ANTHROPIC_API_KEY in .env, or run uv run printer "
                "setup for a Claude subscription, then restart Printer."
            )
            assert await manager.start_strategy("example-crypto-trader")
        assert ask.await_count == 3
        await manager.force_stop_all()

    async def test_a_model_free_strategy_needs_none(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        manager = _make_manager(settings, tracking_store)
        with patch("printer.core.manager.run_strategy_loop", new_callable=AsyncMock):
            assert await manager.start_strategy("noop")
        await manager.force_stop_all()

    @pytest.mark.parametrize("auto_resume", [True, False])
    async def test_a_resume_runs_without_one(
        self, settings: Settings, tracking_store: TrackingStore, auto_resume: bool
    ):
        sid = await seed_stopped_session(tracking_store, strategy="example-crypto-trader")
        manager = _make_manager(settings, tracking_store)
        with patch("printer.core.manager.run_strategy_loop", new_callable=AsyncMock):
            await manager.resume_session(sid, auto_resume=auto_resume)
            assert [e.session_id for e in manager.list_active()] == [sid]
        await manager.force_stop_all()


class TestLiveAllocationRequired:
    """Live, a strategy runs only with a capital allocation: its own, its base's, or
    its overrides.live one."""

    _REFUSAL = (
        "Strategy 'bare' can't run. Live trading needs a capital allocation: set "
        "capital_allocation in the strategy file, or overrides.live.capital_allocation. "
        "Strategy files are cached on first read, so restart Printer after the edit (in "
        "Docker, rebuild the image)."
    )

    @pytest.fixture(autouse=True)
    def _strategies(self, tmp_path: Path) -> Iterator[None]:
        strategies_dir = tmp_path / "strategies"
        strategies_dir.mkdir()
        files = {
            "bare": "name: bare\nharness: noop\nstrategy: x\n",
            "funded": "name: funded\nharness: noop\nstrategy: x\ncapital_allocation: 1000\n",
            "variant": "name: variant\nextends: funded\n",
            "live-funded": (
                "name: live-funded\nharness: noop\nstrategy: x\n"
                "overrides:\n  live:\n    capital_allocation: 250\n"
            ),
        }
        for name, text in files.items():
            (strategies_dir / f"{name}.yml").write_text(text)
        with patch("printer.core.strategy._strategies_dir", return_value=strategies_dir):
            yield

    async def test_live_refuses_to_start_without_one(self, tracking_store: TrackingStore):
        manager = _make_manager(make_settings(trading_mode=TradingMode.LIVE), tracking_store)
        with pytest.raises(StartRefusedError) as refused:
            await manager.start_strategy("bare")
        assert str(refused.value) == self._REFUSAL
        assert manager.list_active() == []

    async def test_live_refuses_to_resume_without_one(self, tracking_store: TrackingStore):
        sid = await seed_stopped_session(tracking_store, strategy="bare")
        manager = _make_manager(make_settings(trading_mode=TradingMode.LIVE), tracking_store)
        with pytest.raises(StartRefusedError):
            await manager.resume_session(sid)
        session = await tracking_store.get_session(sid)
        assert session is not None
        assert session.status == SessionStatus.STOPPED

    @pytest.mark.parametrize(
        ("name", "allocation"), [("variant", Decimal("1000")), ("live-funded", Decimal("250"))]
    )
    async def test_live_runs_an_inherited_or_live_override_allocation(
        self, tracking_store: TrackingStore, name: str, allocation: Decimal
    ):
        manager = _make_manager(make_settings(trading_mode=TradingMode.LIVE), tracking_store)
        with patch("printer.core.manager.run_strategy_loop", new_callable=AsyncMock) as loop:
            await manager.start_strategy(name)
        assert loop.call_args.args[0].capital_allocation == allocation

    async def test_paper_runs_without_one(self, settings: Settings, tracking_store: TrackingStore):
        with patch("printer.core.manager.run_strategy_loop", new_callable=AsyncMock):
            assert await _make_manager(settings, tracking_store).start_strategy("bare")
        sid = await seed_stopped_session(tracking_store, strategy="bare")
        with patch("printer.core.manager.resume_strategy_loop", new_callable=AsyncMock):
            assert await _make_manager(settings, tracking_store).resume_session(sid) == sid

    async def test_boot_leaves_a_refused_session_stopped_and_pages(
        self, tracking_store: TrackingStore
    ):
        await tracking_store.create_session("live", "bare", "noop", "")
        manager = _make_manager(make_settings(trading_mode=TradingMode.LIVE), tracking_store)

        with structlog.testing.capture_logs() as logs:
            alerts = await _boot(manager, tracking_store)

        [refused] = [e for e in logs if e["event"] == "session_auto_resume_refused"]
        assert refused["reason"] == self._REFUSAL
        assert "exc_info" not in refused
        alerts.send_nowait.assert_called_once()
        body = alerts.send_nowait.call_args.args[2]
        assert body.startswith("bare (session live) is stopped")
        assert body.endswith(f"Reason: {self._REFUSAL}")
        assert await tracking_store.get_active_session_ids() == []
        session = await tracking_store.get_session("live")
        assert session is not None
        assert session.status == SessionStatus.STOPPED


class TestStopSession:
    async def test_stop_by_session_id(self, settings: Settings, tracking_store: TrackingStore):
        manager = _make_manager(settings, tracking_store)

        # A strategy task that waits for its stop signal
        stop_requested = None

        async def _fake_loop(*args, **kwargs):
            nonlocal stop_requested
            stop_requested = args[2]  # the 3rd positional arg
            await stop_requested.wait()

        with patch("printer.core.manager.run_strategy_loop", side_effect=_fake_loop):
            session_id = await manager.start_strategy("noop")
            await asyncio.sleep(0.05)

            result = await manager.stop_session(session_id)
            assert result is True
            assert stop_requested is not None
            assert stop_requested.is_set()

    async def test_stop_sets_stopping_status(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        """stop_session should immediately set DB status to STOPPING."""
        manager = _make_manager(settings, tracking_store)

        with patch("printer.core.manager.run_strategy_loop", side_effect=fake_loop):
            session_id = await manager.start_strategy("noop")
            await asyncio.sleep(0.05)

            await manager.stop_session(session_id)

            session = await tracking_store.get_session(session_id)
            assert session is not None
            assert session.status == SessionStatus.STOPPING

    async def test_stop_session_nonexistent(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        manager = _make_manager(settings, tracking_store)
        result = await manager.stop_session("nonexistent")
        assert result is False


class TestForceStopSession:
    async def test_force_stop_cancels_task(self, settings: Settings, tracking_store: TrackingStore):
        """force_stop_session should cancel the asyncio task."""
        manager = _make_manager(settings, tracking_store)

        with patch("printer.core.manager.run_strategy_loop", side_effect=fake_loop):
            session_id = await manager.start_strategy("noop")
            await asyncio.sleep(0.05)

            result = await manager.force_stop_session(session_id)
            assert result is True

    async def test_force_stop_nonexistent(self, settings: Settings, tracking_store: TrackingStore):
        manager = _make_manager(settings, tracking_store)
        result = await manager.force_stop_session("nonexistent")
        assert result is False

    async def test_force_stop_orphaned_stopping_session(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        """force_stop marks an orphaned STOPPING session as STOPPED via DB fallback."""
        manager = _make_manager(settings, tracking_store)

        # Simulate session left in STOPPING after process crash (no in-memory task).
        session_id = "orphaned-stopping-001"
        await tracking_store.create_session(session_id, "noop", "claude-code", "opus")
        await tracking_store.mark_session_stopping(session_id)

        result = await manager.force_stop_session(session_id)
        assert result is True

        session = await tracking_store.get_session(session_id)
        assert session is not None
        assert session.status == SessionStatus.STOPPED
        assert session.ended_at is not None

    async def test_force_stop_orphaned_running_session(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        """force_stop also works for orphaned RUNNING sessions."""
        manager = _make_manager(settings, tracking_store)

        session_id = "orphaned-running-001"
        await tracking_store.create_session(session_id, "noop", "claude-code", "opus")

        result = await manager.force_stop_session(session_id)
        assert result is True

        session = await tracking_store.get_session(session_id)
        assert session is not None
        assert session.status == SessionStatus.STOPPED

    async def test_orphaned_stop_is_labelled_in_the_lifecycle_log(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        """A session stopped from the DB is not the same event as a clean shutdown."""
        manager = _make_manager(settings, tracking_store)

        session_id = "orphaned-labelled-001"
        await tracking_store.create_session(session_id, "noop", "claude-code", "opus")
        await manager.force_stop_session(session_id)

        events = await tracking_store.get_session_lifecycle_events(session_id)
        assert [(e.event, e.reason) for e in events] == [
            (LifecycleEvent.STOPPED, StopReason.ORPHANED.value)
        ]

    async def test_force_stop_already_stopped_returns_false(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        """force_stop returns False for an already-STOPPED session."""
        manager = _make_manager(settings, tracking_store)

        session_id = "already-stopped-001"
        await tracking_store.create_session(session_id, "noop", "claude-code", "opus")
        await tracking_store.complete_session(session_id, SessionStatus.STOPPED)

        result = await manager.force_stop_session(session_id)
        assert result is False


class TestResumeSession:
    async def test_resume_stopped_session(self, settings: Settings, tracking_store: TrackingStore):
        manager = _make_manager(settings, tracking_store)

        # Create and stop a session
        with patch("printer.core.manager.run_strategy_loop", new_callable=AsyncMock):
            session_id = await manager.start_strategy("noop")
            # Wait for task to complete (it returns immediately since mock is AsyncMock)
            await asyncio.sleep(0.05)

        # Mark session as stopped
        await tracking_store.complete_session(session_id, SessionStatus.STOPPED)

        with patch(
            "printer.core.manager.resume_strategy_loop", new_callable=AsyncMock
        ) as mock_resume:
            resumed_id = await manager.resume_session(session_id)
            assert resumed_id == session_id
            assert mock_resume.called

    async def test_resume_nonexistent_session_raises(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        manager = _make_manager(settings, tracking_store)
        with pytest.raises(ValueError, match="not found"):
            await manager.resume_session("nonexistent")

    async def test_resume_without_its_strategy_file_is_refused_with_the_reason(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        """Refused like any other start, so the dashboard shows why, not a bare 500."""
        await tracking_store.create_session("s1", "retired", "claude_agent_sdk", "opus")
        await tracking_store.complete_session("s1", SessionStatus.STOPPED)
        manager = _make_manager(settings, tracking_store)
        with pytest.raises(StartRefusedError) as refused:
            await manager.resume_session("s1")
        assert str(refused.value) == "Strategy 'retired' can't run. Its strategy file wasn't found."

    @pytest.mark.parametrize(
        ("chain", "says"),
        [
            ([], "extends 'gone-base', which wasn't found"),
            (["variant"], "extends 'variant', which extends 'gone-base', which wasn't found"),
            (
                ["variant", "example-middle"],
                (
                    "extends 'variant', which extends 'example-middle', which extends "
                    "'gone-base', which wasn't found"
                ),
            ),
        ],
    )
    async def test_resume_names_a_missing_base_down_its_chain(
        self,
        settings: Settings,
        tracking_store: TrackingStore,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        chain: list[str],
        says: str,
    ):
        """Its own file is there: the refusal says which file it extends and how that
        leads to the one missing."""
        files = ["example-child", *chain, "gone-base"]
        for name, base in itertools.pairwise(files):
            (tmp_path / f"{name}.yml").write_text(f"name: {name}\nextends: {base}\n")
        monkeypatch.setattr("printer.core.strategy._strategies_dir", lambda: tmp_path)
        await tracking_store.create_session("s1", "example-child", "claude_agent_sdk", "opus")
        await tracking_store.complete_session("s1", SessionStatus.STOPPED)
        manager = _make_manager(settings, tracking_store)
        with pytest.raises(StartRefusedError) as refused:
            await manager.resume_session("s1")
        assert str(refused.value) == f"Strategy file 'example-child.yml' {says}"

    async def test_boot_refuses_a_strategy_file_that_doesnt_load(
        self,
        settings: Settings,
        tracking_store: TrackingStore,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """A refusal with the reason on one line, as for a missing file: no traceback,
        no exception type in the alert."""
        (tmp_path / "example-broken.yml").write_text("name: example-broken\nmodel: @x\n")
        monkeypatch.setattr("printer.core.strategy._strategies_dir", lambda: tmp_path)
        await tracking_store.create_session("s1", "example-broken", "noop", "")
        manager = _make_manager(settings, tracking_store)

        with structlog.testing.capture_logs() as logs:
            alerts = await _boot(manager, tracking_store)

        reason = (
            "Strategy file 'example-broken.yml' has invalid YAML at line 2, column 8: "
            "found character '@' that cannot start any token"
        )
        [refused] = [e for e in logs if e["event"] == "session_auto_resume_refused"]
        assert refused["reason"] == reason
        assert not [e for e in logs if e["event"] == "session_auto_resume_failed"]
        assert alerts.send_nowait.call_args.args[2].endswith(f"\nReason: {reason}")

    @pytest.mark.parametrize("at_boot", [False, True], ids=["resume", "boot"])
    async def test_an_unknown_field_is_refused_until_fixed(
        self,
        settings: Settings,
        tracking_store: TrackingStore,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        at_boot: bool,
    ):
        """Likeliest after an upgrade (a field the strategy no longer takes): one line,
        no traceback, and the session stays stopped until its file is fixed."""
        good = "name: example-schema\nharness: noop\nstrategy: Example mandate.\n"
        (tmp_path / "example-schema.yml").write_text(good + "favourite_colour: blue\n")
        monkeypatch.setattr("printer.core.strategy._strategies_dir", lambda: tmp_path)
        await tracking_store.create_session("s1", "example-schema", "noop", "")
        manager = _make_manager(settings, tracking_store)
        reason = (
            "Strategy file 'example-schema.yml' sets favourite_colour, but the strategy "
            "schema has no such field"
        )

        if at_boot:
            with structlog.testing.capture_logs() as logs:
                alerts = await _boot(manager, tracking_store)
            [refused] = [e for e in logs if e["event"] == "session_auto_resume_refused"]
            assert refused["reason"] == reason
            assert not [e for e in logs if e["event"] == "session_auto_resume_failed"]
            alerts.send_nowait.assert_called_once()
            assert alerts.send_nowait.call_args.args[2].endswith(f"\nReason: {reason}")
        else:
            await tracking_store.complete_session("s1", SessionStatus.STOPPED)
            with pytest.raises(StartRefusedError) as refused_error:
                await manager.resume_session("s1")
            assert str(refused_error.value) == reason

        assert await tracking_store.get_active_session_ids() == []
        session = await tracking_store.get_session("s1")
        assert session is not None and session.status == SessionStatus.STOPPED

        (tmp_path / "example-schema.yml").write_text(good)
        with patch("printer.core.manager.resume_strategy_loop", new_callable=AsyncMock):
            assert await manager.resume_session("s1") == "s1"

    async def test_boot_refuses_a_stored_name_outside_the_allowlist(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        """Stored before names were limited: a refusal like any unstartable session's,
        not a crash with a traceback."""
        await tracking_store.create_session("s1", "Example Old.v1", "noop", "")
        manager = _make_manager(settings, tracking_store)

        with structlog.testing.capture_logs() as logs:
            alerts = await _boot(manager, tracking_store)

        [refused] = [e for e in logs if e["event"] == "session_auto_resume_refused"]
        assert refused["reason"].startswith("Invalid strategy name: 'Example Old.v1'.")
        assert not [e for e in logs if e["event"] == "session_auto_resume_failed"]
        alerts.send_nowait.assert_called_once()
        assert await tracking_store.get_active_session_ids() == []
        session = await tracking_store.get_session("s1")
        assert session is not None and session.status == SessionStatus.STOPPED

    async def test_resume_running_session_raises(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        manager = _make_manager(settings, tracking_store)

        with patch("printer.core.manager.run_strategy_loop", new_callable=AsyncMock):
            session_id = await manager.start_strategy("noop")
            await asyncio.sleep(0.05)

        # Session is still running (not stopped)
        session = await tracking_store.get_session(session_id)
        assert session is not None
        assert session.status != SessionStatus.STOPPED

        with pytest.raises(ValueError, match="not stopped"):
            await manager.resume_session(session_id)


class TestSessionKeepsItsBroker:
    """A session's broker never changes: a resume is refused once its strategy's markets
    are at another, and whatever else changed in the file, only then."""

    @pytest.fixture(autouse=True)
    def _files(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self._dir = tmp_path
        monkeypatch.setattr("printer.core.strategy._strategies_dir", lambda: tmp_path)

    def _write(self, name: str, *markets: MarketType) -> None:
        text = f"name: {name}\nharness: noop\nstrategy: x\nmarkets: [{', '.join(markets)}]\n"
        (self._dir / f"{name}.yml").write_text(text)

    @pytest.mark.parametrize("at_boot", [False, True], ids=["resume", "boot"])
    @pytest.mark.parametrize(
        ("began", "now", "own", "other"),
        [
            (MarketType.STOCKS, MarketType.PREDICTION, "Alpaca", "Kalshi"),
            (MarketType.PREDICTION, MarketType.CRYPTO, "Kalshi", "Alpaca"),
        ],
        ids=["to-kalshi", "to-alpaca"],
    )
    async def test_another_broker_is_refused(
        self,
        settings: Settings,
        tracking_store: TrackingStore,
        at_boot: bool,
        began: MarketType,
        now: MarketType,
        own: str,
        other: str,
    ):
        """At boot it alerts once and no later boot retries it. The way out it names works."""
        self._write("mover", now)
        await tracking_store.create_session("s1", "mover", "noop", "", began)
        manager = _make_manager(settings, tracking_store)
        reason = (
            f"Strategy 'mover' can't resume this session. Its markets are now at {other}, but "
            f"the session started at {own}, the only broker Printer reconciles it with. If the "
            "session still holds anything, liquidate it. Then start the strategy as a new "
            "session."
        )

        if at_boot:
            alerts = await _boot(manager, tracking_store)
            alerts.send_nowait.assert_called_once()
            assert alerts.send_nowait.call_args.args[2] == (
                "mover (session s1) is stopped, its positions and open orders unmanaged. Resume "
                f"it by hand once fixed: a restart alone won't bring it back.\nReason: {reason}"
            )
        else:
            await tracking_store.complete_session("s1", SessionStatus.STOPPED)
            with pytest.raises(StartRefusedError) as refused:
                await manager.resume_session("s1")
            assert str(refused.value) == reason

        assert manager.list_active() == []
        assert await tracking_store.get_active_session_ids() == []
        session = await tracking_store.get_session("s1")
        assert session is not None and session.status == SessionStatus.STOPPED

        assert await manager.liquidate_session("s1") is not None
        with patch("printer.core.manager.run_strategy_loop", new_callable=AsyncMock):
            assert await manager.start_strategy("mover") != "s1"

    @pytest.mark.parametrize(
        ("began", "now", "recorded"),
        [
            ({MarketType.STOCKS}, [MarketType.STOCKS], "stocks"),
            ({MarketType.STOCKS}, [MarketType.STOCKS, MarketType.OPTIONS], "options,stocks"),
            ({MarketType.STOCKS, MarketType.CRYPTO}, [MarketType.STOCKS], "crypto,stocks"),
            ({MarketType.STOCKS}, [MarketType.CRYPTO], "crypto,stocks"),
            # Recorded before a strategy had to stay within one broker.
            (
                {MarketType.STOCKS, MarketType.PREDICTION},
                [MarketType.PREDICTION],
                "prediction,stocks",
            ),
        ],
        ids=["unchanged", "added", "removed", "replaced", "both-brokers"],
    )
    async def test_other_markets_at_its_broker_resume(
        self,
        settings: Settings,
        tracking_store: TrackingStore,
        began: set[MarketType],
        now: list[MarketType],
        recorded: str,
    ):
        """The session records each market it is given and keeps the ones it had, in which
        it may still hold something."""
        self._write("same", *now)
        await tracking_store.create_session("s1", "same", "noop", "", frozenset(began))
        await tracking_store.complete_session("s1", SessionStatus.STOPPED)
        manager = _make_manager(settings, tracking_store)
        with patch("printer.core.orchestrator._strategy_loop", new_callable=AsyncMock):
            assert await manager.resume_session("s1") == "s1"
            [entry] = manager.list_active()
            await entry.task
        session = await tracking_store.get_session("s1")
        assert session is not None and session.market == recorded

    async def test_a_boot_resumes_every_sleeping_session_of_unchanged_strategies(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        """Five on two brokers, each picking up what is left of its sleep."""
        fleet = {
            "shares": [MarketType.STOCKS],
            "coins": [MarketType.CRYPTO],
            "spreads": [MarketType.STOCKS, MarketType.OPTIONS],
            "contracts": [MarketType.PREDICTION],
            "more-contracts": [MarketType.PREDICTION],
        }
        wakes = {}
        for hours, (name, markets) in enumerate(fleet.items(), start=1):
            self._write(name, *markets)
            sid = f"s-{name}"
            await tracking_store.create_session(sid, name, "noop", "", frozenset(markets))
            cycle_id = await create_test_cycle(tracking_store, sid)
            wakes[sid] = datetime.now(UTC) + timedelta(hours=hours)
            await tracking_store.set_next_wake_at(sid, cycle_id, wakes[sid])
        manager = _make_manager(settings, tracking_store)

        with patch("printer.core.manager.resume_strategy_loop", new_callable=AsyncMock) as loop:
            alerts = await _boot(manager, tracking_store)

        assert {c.args[3].id: c.kwargs["initial_sleep_wake_at"] for c in loop.call_args_list} == (
            wakes
        )
        assert {c.args[0].name: c.args[0].markets for c in loop.call_args_list} == fleet
        alerts.send_nowait.assert_not_called()


class TestWakeSession:
    async def test_wake_sets_event(self, settings: Settings, tracking_store: TrackingStore):
        manager = _make_manager(settings, tracking_store)

        with patch("printer.core.manager.run_strategy_loop", side_effect=fake_loop):
            session_id = await manager.start_strategy("noop")
            await asyncio.sleep(0.05)

            result = await manager.wake_session(session_id)
            assert result is True

            # Verify the wake event is set
            entry = manager._entries.get("noop")
            assert entry is not None
            assert entry.wake.is_set()

            # Clean up
            await manager.stop_all(timeout=5.0)

    async def test_wake_nonexistent_returns_false(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        manager = _make_manager(settings, tracking_store)
        result = await manager.wake_session("nonexistent")
        assert result is False


class TestStopAll:
    async def test_stop_all(self, settings: Settings, tracking_store: TrackingStore):
        manager = _make_manager(settings, tracking_store)

        with patch("printer.core.manager.run_strategy_loop", side_effect=fake_loop):
            await manager.start_strategy("noop")
            await asyncio.sleep(0.05)

            active = manager.list_active()
            assert len(active) == 1

            assert await manager.stop_all(timeout=5.0) is True
            active = manager.list_active()
            assert len(active) == 0

    async def test_stop_all_times_out_and_leaves_entries_for_force_stop(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        """A strategy runs its current cycle to completion, so a deploy landing
        mid-cycle can't drain. stop_all must return at the deadline and keep the
        entries — clearing them would leave force_stop_all nothing to cancel."""
        cleanup = 1.0

        async def unstoppable_loop(*args: object, **kwargs: object) -> None:
            # Mirrors the orchestrator: ignores the shutdown event mid-cycle, and
            # its finally is shielded, so cancelling is not instant. Without that
            # the timing assertion below cannot tell the two implementations apart.
            try:
                await asyncio.sleep(300)
            except asyncio.CancelledError:
                await asyncio.shield(asyncio.sleep(cleanup))
                raise

        manager = _make_manager(settings, tracking_store)
        with patch("printer.core.manager.run_strategy_loop", side_effect=unstoppable_loop):
            await manager.start_strategy("noop")
            await asyncio.sleep(0.05)

            started = time.monotonic()
            assert await manager.stop_all(timeout=0.2) is False
            elapsed = time.monotonic() - started

            # wait_for would cancel at the deadline and then await that teardown,
            # returning at ~0.2 + cleanup and spending budget the caller needs.
            assert elapsed < cleanup, f"stop_all overran its timeout: {elapsed:.2f}s"
            assert len(manager.list_active()) == 1

            await manager.force_stop_all()
            assert len(manager.list_active()) == 0

    @pytest.mark.parametrize("compose", _COMPOSE_FILES)
    def test_shutdown_budget_fits_the_docker_grace_period(self, compose: str):
        """Overrunning stop_grace_period is a SIGKILL, not a timeout — pin the
        budget against the compose files. Each term is read from where it lives;
        a copy here would keep passing after someone edited the real one."""
        from printer.core.manager import _FORCE_STOP_SECONDS
        from printer.dashboard.web import _GRACEFUL_STOP_SECONDS, HTTP_DRAIN_SECONDS
        from printer.support.alerts import _CLOSE_DRAIN_SECONDS
        from printer.tracking._base import _DETACHED_DRAIN_SECONDS

        text = (PROJECT_ROOT / compose).read_text()
        match = re.search(r"stop_grace_period:\s*(\d+)s", text)
        assert match is not None, f"stop_grace_period missing from {compose}"
        grace = float(match.group(1))
        # Not enforced anywhere — manager.shutdown/mcp_host.stop are unbounded,
        # so this reserves room rather than guaranteeing it. The bounded alert
        # and store close() drains come out of it.
        tail_allowance = 5.0
        drains = _CLOSE_DRAIN_SECONDS + _DETACHED_DRAIN_SECONDS
        assert drains < tail_allowance, f"close() drains {drains}s eat the whole tail allowance"
        budget = HTTP_DRAIN_SECONDS + _GRACEFUL_STOP_SECONDS + _FORCE_STOP_SECONDS + tail_allowance
        assert budget <= grace, f"{compose}: shutdown budget {budget}s exceeds grace {grace}s"

    @pytest.mark.parametrize("compose", _COMPOSE_FILES)
    def test_compose_runs_an_init(self, compose: str):
        """Chrome's zygote and crashpad helpers outlive every browser teardown; with
        the app as PID 1 nothing reaps them and they pile up as zombies."""
        assert re.search(r"^\s+init:\s*true\b", (PROJECT_ROOT / compose).read_text(), re.M)

    @pytest.mark.parametrize("compose", _COMPOSE_FILES)
    def test_compose_keeps_only_the_root_caps_in_use(self, compose: str):
        """Without KILL, docker-init can't forward a stop to the server, a different
        uid: it exits at once and the server dies without shutting down."""
        service = yaml.safe_load((PROJECT_ROOT / compose).read_text())["services"]["printer"]

        assert service["cap_drop"] == ["ALL"]
        assert sorted(service["cap_add"]) == ["DAC_OVERRIDE", "KILL", "SETGID", "SETUID"]
        assert service["security_opt"] == ["no-new-privileges:true"]

    async def test_shutdown_closes_the_embedding_gate(
        self,
        settings: Settings,
        tracking_store: TrackingStore,
        monkeypatch: pytest.MonkeyPatch,
    ):
        monkeypatch.setattr("printer.agents.sleep.relevance._load_model", lambda: object())
        manager = _make_manager(settings, tracking_store)
        assert await manager.embedding_gate.warmup()

        await manager.shutdown()

        with pytest.raises(RuntimeError, match="shutdown"):
            await manager.embedding_gate.classify_batch(["x"], query="q")


class TestBootSweep:
    """What the dashboard lifespan does with the sessions the last process left."""

    async def test_boot_after_kill_alerts_once(self, tracking_store: TrackingStore):
        from printer.dashboard.web import _sweep_on_boot

        await tracking_store.create_session("killed", "noop", "claude_agent_sdk", "opus")
        alerts = Mock(spec=AlertManager)

        assert await _sweep_on_boot(tracking_store, alerts) == ["killed"]

        alerts.send_nowait.assert_called_once()
        assert alerts.send_nowait.call_args[0][0] is AlertEvent.UNCLEAN_RESTART
        assert alerts.send_nowait.call_args[0][2].startswith("1 session was mid-run")
        assert alerts.send_nowait.call_args.kwargs["severity"] == "critical"

    async def test_boot_after_clean_shutdown_is_quiet(self, tracking_store: TrackingStore):
        from printer.dashboard.web import _sweep_on_boot

        await tracking_store.create_session("deployed", "noop", "claude_agent_sdk", "opus")
        # Graceful shutdown: flag first, then stop.
        await tracking_store.mark_sessions_for_restart(["deployed"])
        await tracking_store.complete_session("deployed", SessionStatus.STOPPED)
        alerts = Mock(spec=AlertManager)

        assert await _sweep_on_boot(tracking_store, alerts) == ["deployed"]
        alerts.send_nowait.assert_not_called()

    async def test_boot_after_a_shutdown_killed_mid_stop_is_quiet(
        self, tracking_store: TrackingStore
    ):
        """The flags landed before the grace expired: still running/sleeping, but a deploy."""
        from printer.dashboard.web import _sweep_on_boot

        await tracking_store.create_session("running", "noop", "claude_agent_sdk", "opus")
        await tracking_store.create_session("sleeping", "noop", "claude_agent_sdk", "opus")
        cycle_id = await tracking_store.create_cycle(
            harness="claude_agent_sdk",
            model="opus",
            agent_role=AgentRole.AGENT,
            session_id="sleeping",
        )
        await tracking_store.set_next_wake_at(
            "sleeping", cycle_id, datetime.now(UTC) + timedelta(hours=1)
        )
        await tracking_store.mark_sessions_for_restart(["running", "sleeping"])
        alerts = Mock(spec=AlertManager)

        assert sorted(await _sweep_on_boot(tracking_store, alerts)) == ["running", "sleeping"]
        alerts.send_nowait.assert_not_called()

    async def test_crash_between_sweep_and_resume_keeps_sessions_resumable(
        self, tracking_store: TrackingStore
    ):
        """A bad build that dies in startup after the sweep must not orphan the fleet."""
        from printer.dashboard.web import _sweep_on_boot

        await tracking_store.create_session("killed", "noop", "claude_agent_sdk", "opus")
        await _sweep_on_boot(tracking_store, Mock(spec=AlertManager))
        # ...the process dies here, before the resume loop...
        alerts = Mock(spec=AlertManager)
        assert await _sweep_on_boot(tracking_store, alerts) == ["killed"]
        alerts.send_nowait.assert_not_called()

    async def test_failed_auto_resume_clears_restart_flag_and_pages(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        """A resume that raises isn't retried every boot, nor counted as live capital."""
        await tracking_store.create_session("gone", "no-such-strategy", "claude_agent_sdk", "opus")

        alerts = await _boot(_make_manager(settings, tracking_store), tracking_store)

        assert await tracking_store.get_active_session_ids() == []
        alerts.send_nowait.assert_called_once()
        event, title, _ = alerts.send_nowait.call_args.args
        assert (event, title) == (AlertEvent.SESSION_NOT_RESUMED, "Session Not Resumed")
        assert alerts.send_nowait.call_args.kwargs == {
            "severity": "critical",
            "session_id": "gone",
            "strategy": "no-such-strategy",
        }

    async def test_a_bugs_value_error_keeps_its_traceback(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        await tracking_store.create_session("s1", "noop", "claude_agent_sdk", "opus")
        manager = _make_manager(settings, tracking_store)

        with (
            patch.object(manager, "resume_session", AsyncMock(side_effect=ValueError("bug"))),
            structlog.testing.capture_logs() as logs,
        ):
            alerts = await _boot(manager, tracking_store)

        [failed] = [e for e in logs if e["event"] == "session_auto_resume_failed"]
        assert failed["exc_info"] is True
        assert alerts.send_nowait.call_args.args[2] == (
            "noop (session s1) is stopped, its positions and open orders unmanaged. Resume it "
            "by hand once fixed: a restart alone won't bring it back.\nReason: ValueError: bug"
        )

    async def test_resumed_session_sends_no_alert(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        await tracking_store.create_session("s1", "noop", "claude_agent_sdk", "opus")
        manager = _make_manager(settings, tracking_store)

        with patch("printer.core.manager.resume_strategy_loop", new_callable=AsyncMock):
            alerts = await _boot(manager, tracking_store)

        assert [e.session_id for e in manager.list_active()] == ["s1"]
        alerts.send_nowait.assert_not_called()

    async def test_boot_log_names_the_trading_mode_and_restricted_symbols(self):
        """A deploy's trading mode and compliance block are checkable at boot,
        before any cycle runs."""
        from printer.dashboard.web import _lifespan, create_app
        from tests.helpers import make_settings

        settings = make_settings(
            trading_mode=TradingMode.LIVE,
            portfolio_risk=PortfolioRiskLimits(restricted_symbols=["ACME"]),
        )
        app = create_app(manager=Mock(spec=StrategyManager), settings=settings)
        with (
            patch("printer.dashboard.web.TrackingStore.create", side_effect=RuntimeError("stop")),
            structlog.testing.capture_logs() as logs,
            pytest.raises(RuntimeError, match="stop"),
        ):
            async with _lifespan(app):
                pass

        [boot] = [e for e in logs if e["event"] == "printer_starting"]
        assert boot["trading_mode"] == "live"
        assert boot["restricted_symbols"] == ["ACME"]

    @pytest.fixture
    async def opened(self, tmp_path: Path) -> AsyncIterator[list[TrackingStore]]:
        """The stores the lifespan opens, on a file of this test's. Each is closed at
        teardown: its connection thread isn't a daemon, so one left open would hang
        the test run."""
        stores: list[TrackingStore] = []
        create = TrackingStore.create

        async def create_here(*, build_sha: str = "") -> TrackingStore:
            stores.append(await create(tmp_path / "printer.db", build_sha=build_sha))
            return stores[-1]

        with patch("printer.dashboard.web.TrackingStore.create", create_here):
            yield stores
        for store in stores:
            await store.close()

    @staticmethod
    def _host() -> Mock:
        """An MCP host whose start succeeds."""
        from starlette.applications import Starlette

        host = Mock(registry=Mock(), market_data={}, http_app=Starlette())
        host.start, host.stop = AsyncMock(), AsyncMock()
        return host

    @staticmethod
    def _manager() -> Mock:
        return Mock(
            spec=StrategyManager,
            alert_manager=Mock(spec=AlertManager),
            credentials={},
            openai_auth=Mock(),
            documents=Mock(),
            ocr_engine=None,
        )

    async def test_a_failed_startup_closes_the_store_and_raises_its_error(
        self, opened: list[TrackingStore]
    ):
        """Left open, the store's connection thread keeps a failed boot's process alive."""
        from printer.dashboard.web import _lifespan, create_app

        manager = self._manager()
        app = create_app(manager=manager, settings=make_settings())
        bad_key = ValueError("Unable to load PEM file")
        with (
            patch("printer.mcp.host.McpHost.start", AsyncMock(side_effect=bad_key)),
            pytest.raises(ValueError) as raised,
        ):
            async with _lifespan(app):
                pass

        assert raised.value is bad_key
        [store] = opened
        assert store._conn._connection is None
        manager.shutdown.assert_not_awaited()

    async def test_a_startup_failing_after_the_loops_start_stops_everything(
        self, opened: list[TrackingStore]
    ):
        from printer.dashboard.web import _lifespan, create_app

        host = self._host()
        manager = self._manager()
        manager.list_active.return_value = []
        app = create_app(manager=manager, settings=make_settings())
        with (
            patch("printer.mcp.host.McpHost", return_value=host),
            patch("printer.dashboard.web._auto_resume", side_effect=RuntimeError("boom")),
            pytest.raises(RuntimeError, match="boom"),
        ):
            async with _lifespan(app):
                pass

        [store] = opened
        assert store._conn._connection is None
        manager.start.assert_called_once()
        manager.stop_all.assert_awaited_once()
        manager.shutdown.assert_awaited_once()
        host.stop.assert_awaited_once()

    async def test_a_startup_failing_after_a_resume_keeps_its_restart_flag(
        self, opened: list[TrackingStore]
    ):
        """The resumed session reopens during stop_all, after the cleanup marked it,
        and reopening clears the flag: unmarked, the next boot wouldn't resume it."""
        from printer.dashboard import web

        before = await TrackingStore.create()  # the fixture's file, which the boot opens
        await before.create_session("s1", "noop", "noop", "")  # left live by a crash
        await before.close()
        host = self._host()
        manager = self._manager()
        first_step = asyncio.Event()
        sessions: list[asyncio.Task[object]] = []
        entries: list[SimpleNamespace] = []

        async def run_session(sid: str) -> None:
            await first_step.wait()
            await opened[1].reopen_session(
                sid, harness="noop", model="", markets=frozenset({MarketType.STOCKS})
            )

        async def resume(sid: str, *, auto_resume: bool) -> str:
            sessions.append(asyncio.create_task(run_session(sid)))
            entries.append(SimpleNamespace(session_id=sid, stop_requested=asyncio.Event()))
            return sid

        async def stop_all(*, timeout: float) -> bool:
            first_step.set()
            await asyncio.gather(*sessions)
            return True

        manager.resume_session.side_effect = resume
        manager.list_active.side_effect = lambda: entries
        manager.stop_all.side_effect = stop_all
        auto_resume = web._auto_resume

        async def resume_then_fail(*args: Any) -> None:
            await auto_resume(*args)
            raise RuntimeError("after the resumes")

        app = web.create_app(manager=manager, settings=make_settings())
        with (
            patch("printer.mcp.host.McpHost", return_value=host),
            patch("printer.dashboard.web._auto_resume", resume_then_fail),
            pytest.raises(RuntimeError, match="after the resumes"),
        ):
            async with web._lifespan(app):
                pass

        after = await TrackingStore.create()
        assert await after.get_active_session_ids() == ["s1"]

    async def test_a_normal_shutdown_marks_the_sessions_once(self, opened: list[TrackingStore]):
        """The ops monitor reads the log: a normal shutdown logs one mark, as before."""
        from printer.dashboard.web import _lifespan, create_app

        manager = self._manager()
        live = SimpleNamespace(session_id="s1", stop_requested=asyncio.Event())
        manager.list_active.return_value = [live]
        app = create_app(manager=manager, settings=make_settings())
        with (
            patch("printer.mcp.host.McpHost", return_value=self._host()),
            structlog.testing.capture_logs() as logs,
        ):
            async with _lifespan(app):
                pass

        marks = [e for e in logs if e["event"] == "sessions_marked_for_restart"]
        assert [e["count"] for e in marks] == [1]


class TestBackupLoop:
    async def test_backup_loop_sweeps_partials_at_start(
        self, settings: Settings, tracking_store: TrackingStore, tmp_path: Path
    ):
        """A kill mid-backup leaves a partial copy as large as the database; the next
        boot reclaims it, not the next successful backup an interval later."""
        backups = tmp_path / "backups"
        backups.mkdir()
        orphan = backups / "printer-20260101T000000Z.db.part"
        orphan.write_bytes(b"half a copy")
        manager = _make_manager(settings, tracking_store)
        run_backup = Mock()
        with (
            patch("printer.support.paths.DB_PATH", tmp_path / "printer.db"),
            patch("printer.support.backup.run_backup", run_backup),
        ):
            manager._start_backup_loop()
            for _ in range(200):
                if not orphan.exists():
                    break
                await asyncio.sleep(0.01)
            await manager._backup_loop.stop()

        assert not orphan.exists()
        run_backup.assert_not_called()

    async def test_a_failed_backup_leaves_loop_deaths_their_own_alerts(
        self, tracking_store: TrackingStore, tmp_path: Path
    ):
        """A failed backup, then two loops dying within its cooldown: all three page."""
        from pydantic import SecretStr

        settings = make_settings(
            alert_webhook_url=SecretStr("https://hooks.slack.com/services/T/B/X"),
            db_backup_interval_hours=1e-6,
        )
        manager = _make_manager(settings, tracking_store)
        dispatch = AsyncMock()

        async def dies() -> None:
            raise RuntimeError("boom")

        with (
            patch("printer.support.paths.DB_PATH", tmp_path / "printer.db"),
            patch("printer.support.backup.run_backup", side_effect=OSError("disk I/O error")),
            patch.object(manager.alert_manager, "_dispatch", dispatch),
        ):
            manager._start_backup_loop()
            for _ in range(200):
                if dispatch.called:
                    break
                await asyncio.sleep(0.01)
            await manager._backup_loop.stop()
            for loop, name in ((manager._snapshot_loop, "a"), (manager._ops_loop, "b")):
                loop.start(dies(), name=name)
                assert loop._task is not None
                with contextlib.suppress(RuntimeError):
                    await loop._task
            await manager.alert_manager.close()

        titles = [c.args[0] for c in dispatch.call_args_list if c.args[0] != "Disk space low"]
        assert titles == [
            "Database backup failed",
            "Background task crashed: a",
            "Background task crashed: b",
        ]


# ── Reconciliation alarm, replayed over broker failures ──────────────────────

_ALL_ALPACA_CALLS = frozenset(
    {"get_orders_since", "get_order", "get_positions", "get_income_activities"}
)
_ALL_KALSHI_CALLS = frozenset({"get_orders", "get_positions"})
# The manager loop's wait between passes while sessions run, in seconds.
_PASS_GAP = 5.0
# A Kalshi trade that fills mid-outage. All dates and times here are illustrative.
_KALSHI_PRINT = datetime(2026, 3, 5, 21, 0, tzinfo=UTC)


def _t(month: int, day: int, hour: int, minute: int, second: int = 0) -> datetime:
    return datetime(2026, month, day, hour, minute, second, tzinfo=UTC)


@dataclass(frozen=True)
class _Fault:
    """A broker failure: calls to *methods* inside [start, end)
    raise *error* after *cost* seconds (the client's retries included) — the first
    *times* such calls, or all of them when None."""

    broker: BrokerName
    methods: frozenset[str]
    start: datetime
    end: datetime
    error: Callable[[], Exception]
    cost: float
    times: int | None = None


@dataclass(frozen=True)
class _Replay:
    start: datetime
    end: datetime
    faults: tuple[_Fault, ...]
    # Kalshi's read replica lags a new order: the batch omits it and a direct read 404s.
    kalshi_order_listed_at: datetime | None = None
    # Without a resting order, only full passes reach Kalshi.
    kalshi_resting: bool = True


# Four broker failures, from one failed batch to a two-hour outage.
_ONE_FAILED_BATCH = _Replay(
    _t(3, 1, 15, 0),
    _t(3, 1, 15, 15),
    (
        _Fault(
            BrokerName.ALPACA,
            frozenset({"get_orders_since"}),
            _t(3, 1, 15, 5),
            _t(3, 1, 15, 6),
            lambda: AlpacaAPIError(500, "internal server error"),
            cost=6,
            times=1,
        ),
    ),
)
# About 30 s of refused connections. Each fails fast: two retry backoffs, ~3.4 s.
_HALF_A_MINUTE_OF_CONNECT_ERRORS = _Replay(
    _t(3, 2, 3, 0),
    _t(3, 2, 3, 15),
    (
        _Fault(
            BrokerName.ALPACA,
            _ALL_ALPACA_CALLS,
            _t(3, 2, 3, 5),
            _t(3, 2, 3, 5, 30),
            lambda: httpx.ConnectError("All connection attempts failed"),
            cost=3.4,
        ),
    ),
)
# The same blip for a minute, past the 5-pass threshold.
_ONE_MINUTE_OF_CONNECT_ERRORS = replace(
    _HALF_A_MINUTE_OF_CONNECT_ERRORS,
    faults=(replace(_HALF_A_MINUTE_OF_CONNECT_ERRORS.faults[0], end=_t(3, 2, 3, 6)),),
)
_ONE_FAILED_KALSHI_POSITIONS_READ = _Replay(
    _t(3, 3, 14, 0),
    _t(3, 3, 14, 15),
    (
        _Fault(
            BrokerName.KALSHI,
            frozenset({"get_positions"}),
            _t(3, 3, 14, 0),
            _t(3, 3, 14, 15),
            lambda: KalshiAPIError(500, "internal error"),
            cost=2,
            times=1,
        ),
    ),
    kalshi_order_listed_at=_t(3, 3, 14, 2),
)
# Every Alpaca call fails from 19:10 to 21:25: 503s, then connect timeouts
# (3 attempts x ~30 s) from 19:18. Kalshi stays up.
_ALPACA_OUTAGE = _Replay(
    _t(3, 5, 19, 5),
    _t(3, 5, 21, 45),
    (
        _Fault(
            BrokerName.ALPACA,
            _ALL_ALPACA_CALLS,
            _t(3, 5, 19, 10),
            _t(3, 5, 19, 18),
            lambda: AlpacaAPIError(503, "service temporary unavailable"),
            cost=26,
        ),
        _Fault(
            BrokerName.ALPACA,
            _ALL_ALPACA_CALLS,
            _t(3, 5, 19, 18),
            _t(3, 5, 21, 25),
            lambda: httpx.ConnectTimeout(""),
            cost=93,
        ),
    ),
)
# An idle Kalshi fails one full pass, then a 45 s Alpaca blip straddles the next:
# neither is an outage.
_KALSHI_FAILURE_THEN_ALPACA_BLIP = _Replay(
    _t(3, 4, 21, 55),
    _t(3, 4, 22, 15),
    (
        _Fault(
            BrokerName.KALSHI,
            frozenset({"get_positions"}),
            _t(3, 4, 21, 55),
            _t(3, 4, 21, 55, 10),
            lambda: KalshiAPIError(500, "internal error"),
            cost=2,
            times=1,
        ),
        _Fault(
            BrokerName.ALPACA,
            _ALL_ALPACA_CALLS,
            _t(3, 4, 21, 59, 45),
            _t(3, 4, 22, 0, 30),
            lambda: httpx.ConnectError("All connection attempts failed"),
            cost=3.4,
        ),
    ),
    kalshi_resting=False,
)
_TWO_ALPACA_OUTAGES_AN_HOUR_APART = _Replay(
    _t(3, 4, 19, 5),
    _t(3, 4, 20, 35),
    tuple(
        _Fault(
            BrokerName.ALPACA,
            _ALL_ALPACA_CALLS,
            start,
            start + timedelta(minutes=15),
            lambda: AlpacaAPIError(503, "service temporary unavailable"),
            cost=26,
        )
        for start in (_t(3, 4, 19, 10), _t(3, 4, 20, 10))
    ),
)
# Kalshi goes down ten minutes into an Alpaca outage.
_KALSHI_DOWN_DURING_ALPACA_OUTAGE = _Replay(
    _t(3, 4, 19, 5),
    _t(3, 4, 19, 50),
    (
        _Fault(
            BrokerName.ALPACA,
            _ALL_ALPACA_CALLS,
            _t(3, 4, 19, 10),
            _t(3, 4, 19, 40),
            lambda: AlpacaAPIError(503, "service temporary unavailable"),
            cost=26,
        ),
        _Fault(
            BrokerName.KALSHI,
            _ALL_KALSHI_CALLS,
            _t(3, 4, 19, 20),
            _t(3, 4, 19, 40),
            lambda: KalshiAPIError(503, "service unavailable"),
            cost=5,
        ),
    ),
)


async def _drive_reconcile_loop(
    manager: StrategyManager,
    monkeypatch: pytest.MonkeyPatch,
    clock: ManualClock,
    one_pass: Callable[..., Awaitable[frozenset[BrokerName]]],
    on_alert: Callable[..., None],
) -> None:
    """Run the manager's reconcile loop on *clock* with no real wait between passes,
    *one_pass* standing in for run_reconciliation, until it sets the loop's shutdown."""
    monkeypatch.setattr(
        "printer.core.manager.time", SimpleNamespace(monotonic=lambda: clock.now.timestamp())
    )
    manager.alert_manager = Mock(spec=AlertManager)
    manager.alert_manager.send_nowait.side_effect = on_alert
    monkeypatch.setattr("printer.core.reconciliation.run_reconciliation", one_pass)
    monkeypatch.setattr("printer.core.manager._RECONCILIATION_INTERVAL", 0)
    monkeypatch.setattr("printer.core.manager._RECONCILIATION_INTERVAL_IDLE", 0)
    await asyncio.wait_for(manager._shared_reconciliation_loop(), timeout=60)


class _Alert(NamedTuple):
    at: datetime
    title: str
    body: str
    scope: str | None


@dataclass
class _ReplayResult:
    alerts: list[_Alert]
    failed_passes: int = 0
    faulted_calls: int = 0
    kalshi_booked_at: datetime | None = None


async def _run_replay(
    store: TrackingStore,
    monkeypatch: pytest.MonkeyPatch,
    replay: _Replay,
    *,
    alpaca_symbols: tuple[str, ...] = ("SYMA", "SYMB", "SYMC", "SYMD", "SYME"),
) -> tuple[_ReplayResult, AsyncMock]:
    """Run the real reconcile loop over *replay* on a virtual clock, against fake
    brokers: an equity session with a resting order per *alpaca_symbols*, a Kalshi
    session with one unless the replay leaves it idle."""
    from printer.core import reconciliation

    clock = ManualClock(replay.start)
    result = _ReplayResult(alerts=[])
    await store.create_session("sess-stocks", "stocks", "noop", "m", MarketType.STOCKS)
    await store.create_session("sess-kalshi", "kalshi", "noop", "m", MarketType.PREDICTION)
    resting: list[Order] = []
    for i, symbol in enumerate(alpaca_symbols):
        await store.record_session_order(
            f"alp-{i}", f"ptr-sess-sto-{i}", "sess-stocks", "stocks", symbol, "buy", Decimal("10")
        )
        resting.append(
            Order(
                id=f"alp-{i}",
                client_order_id=f"ptr-sess-sto-{i}",
                symbol=symbol,
                qty=Decimal("10"),
                filled_qty=Decimal("0"),
                side=OrderSide.BUY,
                order_type=OrderType.MARKET,
                time_in_force=TimeInForce.GTC,
                status=OrderStatus.NEW,
            )
        )
    if replay.kalshi_resting:
        await store.record_session_order(
            "kal-1",
            "ptr-sess-kal-1",
            "sess-kalshi",
            "kalshi",
            "KXEXAMPLE:yes",
            "buy",
            Decimal("10"),
        )

    def kalshi_order() -> list[ContractOrder]:
        if replay.kalshi_order_listed_at and clock.now < replay.kalshi_order_listed_at:
            return []
        printed = clock.now >= _KALSHI_PRINT
        return [
            ContractOrder(
                order_id="kal-1",
                ticker="KXEXAMPLE",
                outcome_side=ContractSide.YES,
                status=ContractOrderStatus.EXECUTED if printed else ContractOrderStatus.RESTING,
                count=Decimal("10"),
                filled_count=Decimal("10") if printed else Decimal("0"),
                taker_fill_cost=Decimal("4.50") if printed else Decimal("0"),
                client_order_id="ptr-sess-kal-1",
            )
        ]

    def kalshi_positions() -> list[ContractPosition]:
        if clock.now < _KALSHI_PRINT:
            return []
        return [ContractPosition(ticker="KXEXAMPLE", yes_count=Decimal("10"))]

    def read_lag_404() -> None:
        raise KalshiAPIError(404, '{"error":{"code":"not_found"}}')

    hits = [0] * len(replay.faults)

    def scripted(broker: BrokerName, method: str, healthy: Callable[[], object]) -> object:
        async def call(*_a: object, **_k: object) -> object:
            for i, fault in enumerate(replay.faults):
                if (
                    fault.broker == broker
                    and method in fault.methods
                    and fault.start <= clock.now < fault.end
                    and hits[i] != fault.times
                ):
                    hits[i] += 1
                    result.faulted_calls += 1
                    clock.advance(fault.cost)
                    raise fault.error()
            return healthy()

        return call

    manager = _make_manager(make_settings(), store)
    alpaca = cast(AsyncMock, manager._get_reconcile_brokers()[BrokerName.ALPACA])
    kalshi = cast(AsyncMock, manager._get_reconcile_brokers()[BrokerName.KALSHI])
    a, k = BrokerName.ALPACA, BrokerName.KALSHI
    alpaca.get_orders_since.side_effect = scripted(a, "get_orders_since", lambda: resting)
    alpaca.get_order.side_effect = scripted(a, "get_order", lambda: pytest.fail("per-order"))
    alpaca.get_positions.side_effect = scripted(a, "get_positions", list)
    alpaca.get_income_activities.side_effect = scripted(a, "get_income_activities", list)
    kalshi.get_orders.side_effect = scripted(k, "get_orders", kalshi_order)
    kalshi.get_order.side_effect = scripted(k, "get_order", read_lag_404)
    kalshi.get_positions.side_effect = scripted(k, "get_positions", kalshi_positions)
    kalshi.get_markets_by_tickers.side_effect = scripted(k, "get_markets_by_tickers", dict)

    real_pass = reconciliation.run_reconciliation

    async def one_pass(*args: Any, **kwargs: Any) -> frozenset[BrokerName]:
        clock.advance(_PASS_GAP)
        try:
            return await real_pass(*args, **kwargs)
        except Exception:
            result.failed_passes += 1
            raise
        finally:
            row = await store.get_session_order("kal-1")
            if result.kalshi_booked_at is None and row is not None and row.filled_qty:
                result.kalshi_booked_at = clock.now
            if clock.now >= replay.end:
                manager._reconcile_loop.shutdown.set()

    await _drive_reconcile_loop(
        manager,
        monkeypatch,
        clock,
        one_pass,
        lambda _event, title, body, **kw: result.alerts.append(
            _Alert(clock.now, title, body, kw.get("cooldown_scope"))
        ),
    )
    return result, alpaca


class TestReconciliationAlarmReplay:
    """A two-hour Alpaca outage pages once; the short blips don't."""

    @pytest.mark.parametrize(
        ("replay", "failed_passes"),
        [
            pytest.param(_ONE_FAILED_BATCH, 1, id="one-failed-batch"),
            pytest.param(_HALF_A_MINUTE_OF_CONNECT_ERRORS, 4, id="half-a-minute-of-connect-errors"),
            pytest.param(
                _ONE_FAILED_KALSHI_POSITIONS_READ, 1, id="one-failed-kalshi-positions-read"
            ),
            pytest.param(_ONE_MINUTE_OF_CONNECT_ERRORS, 8, id="one-minute-of-connect-errors"),
            pytest.param(_KALSHI_FAILURE_THEN_ALPACA_BLIP, 7, id="kalshi-failure-then-alpaca-blip"),
        ],
    )
    async def test_a_blip_does_not_page(
        self,
        tracking_store: TrackingStore,
        monkeypatch: pytest.MonkeyPatch,
        replay: _Replay,
        failed_passes: int,
    ) -> None:
        result, _ = await _run_replay(tracking_store, monkeypatch, replay)

        assert result.failed_passes == failed_passes
        assert result.alerts == []

    async def test_an_alpaca_outage_pages_once_and_kalshi_keeps_booking(
        self, tracking_store: TrackingStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        result, alpaca = await _run_replay(tracking_store, monkeypatch, _ALPACA_OUTAGE)

        [alert] = result.alerts
        assert (alert.title, alert.scope) == ("Reconciliation Failing", BrokerName.ALPACA)
        # Five minutes of failing passes (~26 s each plus the loop's waits), inside
        # the 503 phase.
        assert _t(3, 5, 19, 15) <= alert.at <= _t(3, 5, 19, 17)
        assert alert.body == (
            "Alpaca: 11 failing passes in a row over 5m\n"
            "Latest: Alpaca API error 503: service temporary unavailable"
        )
        # Fail-fast: one Alpaca call per failing pass, never a fetch per resting order.
        assert result.faulted_calls == result.failed_passes
        alpaca.get_order.assert_not_awaited()
        # Kalshi books its mid-outage fill within a pass or two, not after the outage.
        assert result.kalshi_booked_at is not None
        assert result.kalshi_booked_at - _KALSHI_PRINT < timedelta(minutes=2)

    async def test_an_outage_pages_with_no_resting_orders_on_the_broker(
        self, tracking_store: TrackingStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """With nothing resting at Alpaca only full passes reach it; the fast passes
        between them, Kalshi's alone, leave the streak running."""
        result, _ = await _run_replay(
            tracking_store, monkeypatch, _ALPACA_OUTAGE, alpaca_symbols=()
        )

        [alert] = result.alerts
        assert alert.title == "Reconciliation Failing"
        # Five full passes, 5 min apart.
        assert _t(3, 5, 19, 30) <= alert.at <= _t(3, 5, 19, 40)

    async def test_two_outages_an_hour_apart_page_twice(
        self, tracking_store: TrackingStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        result, _ = await _run_replay(
            tracking_store, monkeypatch, _TWO_ALPACA_OUTAGES_AN_HOUR_APART
        )

        [first, second] = [alert.at for alert in result.alerts]
        assert _t(3, 4, 19, 15) <= first <= _t(3, 4, 19, 17)
        assert _t(3, 4, 20, 15) <= second <= _t(3, 4, 20, 17)

    async def test_a_second_broker_outage_pages_on_its_own(
        self, tracking_store: TrackingStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Kalshi failing while Alpaca's page stands gets its own page, under its own
        cooldown."""
        result, _ = await _run_replay(
            tracking_store, monkeypatch, _KALSHI_DOWN_DURING_ALPACA_OUTAGE
        )

        [alpaca, kalshi] = result.alerts
        assert (alpaca.scope, kalshi.scope) == (BrokerName.ALPACA, BrokerName.KALSHI)
        assert _t(3, 4, 19, 15) <= alpaca.at <= _t(3, 4, 19, 17)
        assert _t(3, 4, 19, 25) <= kalshi.at <= _t(3, 4, 19, 27)
        assert kalshi.body.startswith("Kalshi: ")


async def _page_passes(
    manager: StrategyManager,
    monkeypatch: pytest.MonkeyPatch,
    outcomes: list[frozenset[BrokerName] | Exception],
) -> list[int]:
    """Run the reconcile loop over scripted pass outcomes, 100 s apart; the 1-based
    passes that paged."""
    clock = ManualClock(datetime(2026, 3, 5, tzinfo=UTC))
    paged: list[int] = []
    passes = 0

    async def scripted(*_a: object, **_k: object) -> frozenset[BrokerName]:
        nonlocal passes
        clock.advance(100)
        outcome = outcomes[passes]
        passes += 1
        if passes == len(outcomes):
            manager._reconcile_loop.shutdown.set()
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    await _drive_reconcile_loop(
        manager, monkeypatch, clock, scripted, lambda *_a, **_k: paged.append(passes)
    )
    return paged


def _down(broker: BrokerName) -> ReconciliationError:
    return ReconciliationError({broker: httpx.ConnectTimeout("")}, [broker])


class TestReconciliationStreak:
    async def test_only_a_pass_that_reconciles_the_failing_broker_ends_the_streak(
        self, settings: Settings, tracking_store: TrackingStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A pass that had no work for Alpaca says nothing of Alpaca; a pass that
        reconciles it does."""
        down = _down(BrokerName.ALPACA)
        db_error = RuntimeError("database is locked")
        kalshi_only = frozenset({BrokerName.KALSHI})
        both = frozenset({BrokerName.ALPACA, BrokerName.KALSHI})
        outcomes: list[frozenset[BrokerName] | Exception] = [
            down, down, kalshi_only, down, down, down,  # pages on pass 6
            down,  # latched: no second page in the same outage
            both,  # recovered
            db_error, db_error, db_error, db_error, db_error,  # pages on pass 13
        ]  # fmt: skip

        paged = await _page_passes(_make_manager(settings, tracking_store), monkeypatch, outcomes)

        assert paged == [6, 13]

    async def test_a_kalshi_blip_does_not_end_an_alpaca_streak(
        self, settings: Settings, tracking_store: TrackingStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Nothing rests at Alpaca, so only full passes reach it, and it fails all six.
        A Kalshi failure on a fast pass, then Kalshi's recovery, neither ends Alpaca's
        streak nor counts toward it."""
        alpaca_down, kalshi_down = _down(BrokerName.ALPACA), _down(BrokerName.KALSHI)
        kalshi_only = frozenset({BrokerName.KALSHI})
        outcomes: list[frozenset[BrokerName] | Exception] = [
            alpaca_down, kalshi_only, alpaca_down, kalshi_down, kalshi_only,
            alpaca_down, kalshi_only, alpaca_down, kalshi_only,
            alpaca_down,  # Alpaca's 5th failure: pages on pass 10
            kalshi_only, alpaca_down,
        ]  # fmt: skip

        paged = await _page_passes(_make_manager(settings, tracking_store), monkeypatch, outcomes)

        assert paged == [10]


class TestCrashHandling:
    async def test_on_task_done_marks_session_stopped(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        """When a strategy task crashes, _on_task_done ensures session is STOPPED."""
        manager = _make_manager(settings, tracking_store)
        manager.alert_manager = Mock(spec=AlertManager)

        async def _crashing_loop(*args, **kwargs):
            msg = "boom"
            raise RuntimeError(msg)

        with patch("printer.core.manager.run_strategy_loop", side_effect=_crashing_loop):
            session_id = await manager.start_strategy("noop")
            # Wait for the task to crash and the cleanup callback to finish.
            # The callback schedules an async task (_mark_session_stopped) that
            # goes through the store's transaction path, so we poll briefly.
            for _ in range(40):
                await asyncio.sleep(0.05)
                session = await tracking_store.get_session(session_id)
                if session and session.status == SessionStatus.STOPPED:
                    break

        session = await tracking_store.get_session(session_id)
        assert session is not None
        assert session.status == SessionStatus.STOPPED

        crash_alerts = [
            c
            for c in manager.alert_manager.send_nowait.call_args_list
            if c.args[0] is AlertEvent.SESSION_CRASHED
        ]
        assert len(crash_alerts) == 1
        assert "boom" in crash_alerts[0].args[2]


class TestForceStopOutlivedByItsTask:
    """A force-stop whose wait times out leaves the old task running; when it
    finally finishes, its cleanup must touch only its own session."""

    _LOOP = "printer.core.manager.run_strategy_loop"

    @pytest.fixture(autouse=True)
    def _short_force_stop_wait(self) -> Iterator[None]:
        with patch("printer.core.manager._FORCE_STOP_SECONDS", 0.1):
            yield

    @staticmethod
    def _loops(*loops: Callable[..., Awaitable[None]]) -> Callable[..., Awaitable[None]]:
        """run_strategy_loop stand-in: each start runs the next loop."""
        calls = iter(loops)

        async def loop(*args: object, **kwargs: object) -> None:
            await next(calls)(*args, **kwargs)

        return loop

    @staticmethod
    def _slow_teardown(
        release: asyncio.Event, *, crash: bool = False
    ) -> Callable[..., Awaitable[None]]:
        async def loop(*_args: object, **_kwargs: object) -> None:
            try:
                await asyncio.sleep(300)
            except asyncio.CancelledError:
                await asyncio.shield(release.wait())
                if crash:
                    msg = "teardown boom"
                    raise RuntimeError(msg) from None
                raise

        return loop

    @staticmethod
    async def _finish(manager: StrategyManager, task: asyncio.Task[None]) -> None:
        """Wait for *task* and the cleanup its done-callback schedules."""
        await asyncio.wait([task])
        await asyncio.sleep(0)
        await asyncio.gather(*manager._cleanup_tasks)

    async def _status(self, store: TrackingStore, sid: str) -> SessionStatus:
        session = await store.get_session(sid)
        assert session is not None
        return session.status

    @pytest.mark.parametrize("crash", [False, True])
    async def test_new_same_name_session_survives_the_old_tasks_cleanup(
        self, settings: Settings, tracking_store: TrackingStore, crash: bool
    ):
        manager = _make_manager(settings, tracking_store)
        manager.alert_manager = Mock(spec=AlertManager)
        release = asyncio.Event()
        slow = self._slow_teardown(release, crash=crash)
        with patch(self._LOOP, side_effect=self._loops(slow, fake_loop)):
            old = await manager.start_strategy("noop")
            old_task = manager.list_active()[0].task
            await asyncio.sleep(0.05)
            assert await manager.force_stop_session(old) is True
            assert not old_task.done()

            new = await manager.start_strategy("noop")
            release.set()
            await self._finish(manager, old_task)

            assert await self._status(tracking_store, new) == SessionStatus.RUNNING
            assert [e.session_id for e in manager.list_active()] == [new]
            assert await self._status(tracking_store, old) == SessionStatus.STOPPED
            crashes = [
                c.kwargs["session_id"]
                for c in manager.alert_manager.send_nowait.call_args_list
                if c.args[0] is AlertEvent.SESSION_CRASHED
            ]
            assert crashes == ([old] if crash else [])
            await manager.force_stop_all()

    async def test_resumed_session_survives_its_old_tasks_cleanup(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        """Same session ID: force-stop times out, the operator resumes it, then the
        old task finishes."""

        async def fake_resume(
            _strategy: object,
            services: SessionServices,
            shutdown: asyncio.Event,
            session: Session,
            **_kwargs: object,
        ) -> None:
            await services.store.reopen_session(
                session.id, harness="claude_agent_sdk", model="opus", markets=session.market_types
            )
            await shutdown.wait()

        manager = _make_manager(settings, tracking_store)
        release = asyncio.Event()
        with (
            patch(self._LOOP, side_effect=self._slow_teardown(release)),
            patch("printer.core.manager.resume_strategy_loop", side_effect=fake_resume),
        ):
            sid = await manager.start_strategy("noop")
            old_task = manager.list_active()[0].task
            await asyncio.sleep(0.05)
            await manager.force_stop_session(sid)
            # Stands in for the orchestrator's finally, which runs before the
            # slow teardown and makes the session resumable.
            await tracking_store.complete_session(sid, SessionStatus.STOPPED)

            await manager.resume_session(sid)
            for _ in range(40):
                if await self._status(tracking_store, sid) == SessionStatus.RUNNING:
                    break
                await asyncio.sleep(0.01)
            release.set()
            await self._finish(manager, old_task)

            assert await self._status(tracking_store, sid) == SessionStatus.RUNNING
            assert [e.session_id for e in manager.list_active()] == [sid]
            await manager.force_stop_all()

    async def test_force_stop_all_keeps_a_start_made_during_its_wait(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        manager = _make_manager(_signed_in(settings), tracking_store)
        release = asyncio.Event()
        with (
            patch(self._LOOP, side_effect=self._loops(self._slow_teardown(release), fake_loop)),
            # A wide window so the start below can't miss it under load.
            patch("printer.core.manager._FORCE_STOP_SECONDS", 2.0),
        ):
            await manager.start_strategy("noop")
            old_task = manager.list_active()[0].task
            await asyncio.sleep(0.05)

            stopping = asyncio.create_task(manager.force_stop_all())
            await asyncio.sleep(0)  # into its wait: nothing before it awaits
            started = await manager.start_strategy("example-crypto-trader")
            assert not stopping.done(), "the start must land inside force_stop_all's wait"
            release.set()
            await stopping
            await self._finish(manager, old_task)

            assert [e.session_id for e in manager.list_active()] == [started]
            await manager.force_stop_all()


class TestCancelSessionOrders:
    """Teardown cancels mark an order terminal only once its outcome is certain."""

    async def _order(self, store: TrackingStore, sid: str, symbol: str) -> OrderLog:
        await store.record_session_order(
            order_id="o1",
            client_order_id="c1",
            session_id=sid,
            strategy_name="test-strategy",
            symbol=symbol,
            side="buy",
            qty=Decimal("10"),
        )
        row = await store.get_session_order("o1")
        assert row is not None
        return row

    @pytest.mark.parametrize(
        ("result", "expected"),
        [
            (Decimal("10"), "canceled"),
            # 4 filled before the cancel and aren't booked yet: reconciliation books them.
            (Decimal("6"), "submitted"),
            # The venue didn't confirm: reconciliation records the real outcome.
            (None, "submitted"),
        ],
    )
    async def test_terminal_only_when_confirmed_and_booked(
        self, tracking_store: TrackingStore, result: Decimal | None, expected: str
    ) -> None:
        from printer.core.teardown import cancel_session_orders

        sid = await seed_stopped_session(tracking_store, market=MarketType.PREDICTION)
        row = await self._order(tracking_store, sid, "KXT:no")
        broker = AsyncMock()
        broker.cancel_order.return_value = result

        failed = await cancel_session_orders(
            [row], {BrokerName.KALSHI: broker}, tracking_store.virtual_book
        )

        assert failed == []
        broker.cancel_order.assert_awaited_once_with("o1", symbol="KXT:no")
        after = await tracking_store.get_session_order("o1")
        assert after is not None and after.status == expected

    async def test_a_spread_cancels_once_by_its_parent(self, tracking_store: TrackingStore) -> None:
        """The broker cancels a spread by its parent order, not by a leg's id. Its
        legs stay working for reconciliation to record how they ended."""
        from printer.core.teardown import cancel_session_orders

        sid = await seed_stopped_session(tracking_store, market=MarketType.OPTIONS)
        for order_id, symbol, side in (
            ("leg-long", "SPY270115C00600000", "buy"),
            ("leg-short", "SPY270115C00605000", "sell"),
        ):
            await tracking_store.record_session_order(
                order_id=order_id,
                client_order_id="c-spread",
                session_id=sid,
                strategy_name="test-strategy",
                symbol=symbol,
                side=side,
                qty=Decimal("1"),
                order_class="mleg",
                spread_group_id="parent-1",
            )
        await tracking_store.record_session_order(
            order_id="single",
            client_order_id="c-single",
            session_id=sid,
            strategy_name="test-strategy",
            symbol="SPY270115P00500000",
            side="buy",
            qty=Decimal("1"),
        )
        rows = await tracking_store.get_session_orders(sid, open_only=True)
        broker = AsyncMock()
        broker.cancel_order.return_value = None

        failed = await cancel_session_orders(
            rows, {BrokerName.ALPACA: broker}, tracking_store.virtual_book
        )

        assert failed == []
        assert sorted(c.args[0] for c in broker.cancel_order.await_args_list) == [
            "parent-1",
            "single",
        ]
        still_open = await tracking_store.get_session_orders(sid, open_only=True)
        assert len(still_open) == 3


def _occ(kind: str, strike: int, expiry: str = "270115", root: str = "XYZ") -> str:
    return f"{root}{expiry}{kind}{strike * 1000:08d}"


P54, P55, P56, P53, P50 = (_occ("P", k) for k in (54, 55, 56, 53, 50))
C50, C55, C60, C65, C70 = (_occ("C", k) for k in (50, 55, 60, 65, 70))


def _book_positions(book: Mapping[str, str]) -> list[Position]:
    return [
        Position(
            symbol=symbol,
            qty=Decimal(qty),
            side=OrderSide.BUY if Decimal(qty) > 0 else OrderSide.SELL,
            avg_entry_price=Decimal("1"),
            cost_basis=abs(Decimal(qty)),
            realized_pnl=Decimal("0"),
        )
        for symbol, qty in book.items()
    ]


class TestLongsCoveringShorts:
    """A long option waits while its side (underlying, expiry, type) holds a short."""

    @pytest.mark.parametrize(
        ("book", "waiting"),
        [
            pytest.param({P55: "1", P54: "-1"}, {P55}, id="debit-vertical"),
            pytest.param({P55: "-1", P54: "1"}, {P54}, id="credit-vertical"),
            pytest.param({P50: "1", P55: "-1", C65: "-1", C70: "1"}, {P50, C70}, id="iron-condor"),
            pytest.param({C50: "1", C55: "-2", C60: "1"}, {C50, C60}, id="butterfly"),
            pytest.param({P53: "2", P55: "-1"}, {P53}, id="surplus-long"),
            pytest.param({P55: "1", P56: "1", P54: "-1"}, {P55, P56}, id="two-longs-one-short"),
            pytest.param({P55: "1"}, set(), id="long-only"),
            pytest.param({P54: "-1"}, set(), id="short-only"),
            pytest.param({"XYZ": "-10", "KXT:no": "5", P55: "1"}, set(), id="stock-and-long"),
            pytest.param({P55: "1", _occ("P", 54, expiry="270220"): "-1"}, set(), id="expiry"),
            pytest.param({P55: "1", C60: "-1"}, set(), id="other-type"),
            pytest.param({P55: "1", _occ("P", 54, root="ABC"): "-1"}, set(), id="underlying"),
        ],
    )
    def test_which_longs_wait(self, book: dict[str, str], waiting: set[str]) -> None:
        from printer.core.teardown import longs_covering_shorts

        assert longs_covering_shorts(_book_positions(book)) == waiting


def _order_row(
    order_id: str,
    symbol: str,
    side: str,
    qty: str,
    *,
    filled: str = "0",
    status: str = "accepted",
    order_type: str = "market",
    order_class: str = "simple",
) -> OrderLog:
    return OrderLog(
        order_id=order_id,
        symbol=symbol,
        side=OrderSide(side),
        qty=Decimal(qty),
        filled_qty=Decimal(filled),
        status=status,
        order_type=order_type,
        order_class=order_class,
    )


_LONG_TEN = {"AAPL": "10"}


class TestWorkingCloses:
    """A teardown leaves in place the market orders that already close a position whole."""

    @pytest.mark.parametrize(
        ("book", "orders", "kept"),
        [
            pytest.param(
                _LONG_TEN, [_order_row("a", "AAPL", "sell", "10")], {"a"}, id="sell-the-long"
            ),
            pytest.param(
                {"MSFT": "-5"}, [_order_row("a", "MSFT", "buy", "5")], {"a"}, id="buy-back"
            ),
            pytest.param(
                _LONG_TEN,
                [_order_row("a", "AAPL", "sell", "6"), _order_row("b", "AAPL", "sell", "4")],
                {"a", "b"},
                id="two-summing",
            ),
            pytest.param(
                {"AAPL": "6"},
                [_order_row("a", "AAPL", "sell", "10", filled="4", status="partially_filled")],
                {"a"},
                id="part-filled",
            ),
            pytest.param(
                _LONG_TEN,
                [_order_row("a", "AAPL", "sell", "10", order_type="limit")],
                set(),
                id="limit",
            ),
            pytest.param(
                _LONG_TEN,
                [_order_row("a", "AAPL", "sell", "10", order_type="stop")],
                set(),
                id="stop",
            ),
            pytest.param(_LONG_TEN, [_order_row("a", "AAPL", "sell", "4")], set(), id="part-of-it"),
            pytest.param(
                _LONG_TEN, [_order_row("a", "AAPL", "sell", "12")], set(), id="more-than-it"
            ),
            pytest.param(
                _LONG_TEN, [_order_row("a", "AAPL", "buy", "10")], set(), id="opening-side"
            ),
            pytest.param(
                _LONG_TEN,
                [_order_row("a", "AAPL", "sell", "10", order_class="mleg")],
                set(),
                id="spread-leg",
            ),
            pytest.param({P55: "1"}, [_order_row("a", P55, "sell", "1")], set(), id="long-option"),
            pytest.param(
                {P55: "1", P54: "-1"},
                [_order_row("a", P55, "sell", "1"), _order_row("b", P54, "buy", "1")],
                {"b"},
                id="long-option-beside-its-short",
            ),
            pytest.param(
                _LONG_TEN,
                [_order_row("a", "AAPL", "sell", "10", status="pending_cancel")],
                set(),
                id="pending-cancel",
            ),
            pytest.param(
                _LONG_TEN,
                [_order_row("a", "AAPL", "sell", "10", status="pending_replace")],
                set(),
                id="pending-replace",
            ),
            pytest.param(
                _LONG_TEN,
                [
                    _order_row("a", "AAPL", "sell", "6"),
                    _order_row("b", "AAPL", "sell", "4", status="pending_cancel"),
                ],
                set(),
                id="one-of-two-canceling",
            ),
            pytest.param(_LONG_TEN, [_order_row("a", "MSFT", "sell", "10")], set(), id="not-held"),
        ],
    )
    def test_which_orders_are_kept(
        self, book: dict[str, str], orders: list[OrderLog], kept: set[str]
    ) -> None:
        from printer.core.teardown import working_closes

        assert working_closes(orders, _book_positions(book)) == kept

    def test_a_position_is_marked_while_an_order_works_to_close_it(self) -> None:
        from printer.core.teardown import symbols_closing

        rows = [
            _order_row("sell", "AAPL", "sell", "4"),
            _order_row("buy-back", "MSFT", "buy", "5", status="partially_filled", filled="1"),
            _order_row("canceling", "NVDA", "sell", "10", status="pending_cancel"),
            _order_row("replacing", "AMD", "sell", "10", status="pending_replace"),
            _order_row("adds", "TSLA", "buy", "10", order_type="limit"),
            _order_row("unheld", "IBM", "sell", "10"),
        ]
        held = {"AAPL": "10", "MSFT": "-4", "NVDA": "10", "AMD": "10", "TSLA": "10"}
        positions = {symbol: Decimal(qty) for symbol, qty in held.items()}
        assert symbols_closing(rows, positions) == ["AAPL", "MSFT"]


_WASH_TRADE = "potential wash trade detected. use complex orders"
_WASH_TRADE_BODY = (
    '{"code":40310000,"existing_order_id":"00000000-0000-4000-8000-000000000000",'
    f'"message":"{_WASH_TRADE}","reject_reason":"opposite side market/stop order exists"}}'
)


class _WaitClock:
    """What a liquidation's waits run on in place of real time, so a stalled machine changes
    no outcome. Only its own sleeps, each ending a hair late, and a read that hangs
    (``hang``) move the clock, and neither takes any real time."""

    _limit: tuple[asyncio.Timeout, float | None]

    def __init__(self) -> None:
        self.now = 0.0
        self.during_sleep: Callable[[], object] = lambda: None
        self._sleeps = 0

    def monotonic(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.now += max(seconds, 0) + 1e-6
        self._sleeps += 1
        assert self._sleeps < 60, "the wait never ended"
        self.during_sleep()
        await asyncio.sleep(0)

    def timeout(self, seconds: float | None) -> asyncio.Timeout:
        self._limit = (asyncio.timeout(None), seconds)
        return self._limit[0]

    async def hang(self, *_args: object, **_kwargs: object) -> None:
        """A broker read that never answers: the limit its pass is under runs out."""
        timeout, seconds = self._limit
        if seconds is None:
            pytest.fail("a read under no limit hung")
        self.now += seconds
        timeout.reschedule(asyncio.get_running_loop().time())
        await asyncio.Event().wait()


@pytest.fixture
def wait_clock(monkeypatch: pytest.MonkeyPatch) -> _WaitClock:
    clock = _WaitClock()
    monkeypatch.setattr("printer.core.manager.time", SimpleNamespace(monotonic=clock.monotonic))
    timed = {"sleep": clock.sleep, "timeout": clock.timeout}
    monkeypatch.setattr("printer.core.manager.asyncio", SimpleNamespace(**vars(asyncio) | timed))
    return clock


@pytest.mark.usefixtures("wait_clock")
class TestLiquidateSession:
    """Operator panic-flatten of a stopped session (positions + open orders)."""

    _RECON = "printer.core.reconciliation.run_reconciliation"

    async def test_unknown_session_returns_none(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        manager = _make_manager(settings, tracking_store)
        assert await manager.liquidate_session("does-not-exist") is None

    async def test_running_session_returns_none(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        """A session that isn't STOPPED is refused (zero race with a live cycle)."""
        manager = _make_manager(settings, tracking_store)
        sid = uuid.uuid4().hex[:16]
        await tracking_store.create_session(sid, "test-strategy", "claude_agent_sdk", "opus")
        await tracking_store.mark_session_running(sid)
        assert await manager.liquidate_session(sid) is None

    async def test_a_session_just_stopped_is_liquidated(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        manager = _make_manager(settings, tracking_store)
        sid = await start_then_stop(manager, "noop")
        await seed_position(tracking_store, sid, "AAPL", "10", "100.00", "0")
        with patch(self._RECON, new_callable=AsyncMock):
            result = await manager.liquidate_session(sid)
        assert result == LiquidationResult(closed=1, cancel_failed=[], close_failed={})

    @pytest.mark.parametrize("delete", [False, True], ids=["liquidate", "delete"])
    @pytest.mark.parametrize("read", ["answered", "refused", "hanging"])
    async def test_an_empty_session_reads_the_broker_once_and_sends_nothing(
        self,
        settings: Settings,
        tracking_store: TrackingStore,
        wait_clock: _WaitClock,
        read: str,
        delete: bool,
    ) -> None:
        """A broker that can't be read, as once its keys are revoked, changes neither the
        answer nor the delete."""
        manager = _make_manager(settings, tracking_store)
        sid = await seed_stopped_session(tracking_store, market=MarketType.STOCKS)
        broker = cast(AsyncMock, manager._get_reconcile_brokers()[BrokerName.ALPACA])
        if read == "refused":
            broker.get_orders_since.side_effect = AlpacaAPIError(401, "unauthorized")
        elif read == "hanging":
            broker.get_orders_since.side_effect = wait_clock.hang

        run = manager.delete_session if delete else manager.liquidate_session
        result = await run(sid)

        assert result == LiquidationResult(closed=0, cancel_failed=[], close_failed={})
        assert wait_clock.now == (10 if read == "hanging" else 0)
        reads = (broker.get_orders_since, broker.get_positions, broker.get_income_activities)
        assert [r.await_count for r in reads] == ([1, 1, 1] if read == "answered" else [1, 0, 0])
        broker.cancel_order.assert_not_awaited()
        broker.close_position.assert_not_awaited()
        session = await tracking_store.get_session(sid)
        assert (session and session.status) == (None if delete else SessionStatus.STOPPED)

    async def test_closes_each_position_with_session_coid(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        manager = _make_manager(settings, tracking_store)
        sid = await seed_stopped_session(tracking_store, positions={"AAPL": "10", "MSFT": "-5"})
        broker = cast(AsyncMock, manager._get_reconcile_brokers()[BrokerName.ALPACA])

        with patch(self._RECON, new_callable=AsyncMock) as recon:
            result = await manager.liquidate_session(sid)

        assert result is not None
        assert result.closed == 2
        assert result.close_failed == {}
        assert broker.close_position.await_count == 2
        by_symbol = {c.args[0]: c for c in broker.close_position.await_args_list}
        # Long sells, short buys-to-cover; close qty is absolutised.
        assert by_symbol["AAPL"].args[1] == 10 and by_symbol["AAPL"].kwargs["is_long"] is True
        assert by_symbol["MSFT"].args[1] == 5 and by_symbol["MSFT"].kwargs["is_long"] is False
        for call in broker.close_position.await_args_list:
            assert call.kwargs["client_order_id"].startswith(f"ptr-{sid[:8]}-")
        # A full pass goes before the closes, which are booked from their receipts, and one
        # follows, both for the session and its broker alone.
        assert [
            (c.kwargs["full"], c.kwargs["session_ids"], set(c.kwargs["brokers"]))
            for c in recon.await_args_list
        ] == [(True, {sid}, {BrokerName.ALPACA})] * 2
        session = await tracking_store.get_session(sid)
        assert session is not None and session.status == SessionStatus.STOPPED

    async def test_receipt_flattens_book_keeps_session(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        """End state: book is flat and the session is still resumable."""
        manager = _make_manager(settings, tracking_store)
        sid = await seed_stopped_session(tracking_store, positions={"AAPL": "10"})

        with patch(self._RECON, new_callable=AsyncMock):
            result = await manager.liquidate_session(sid)

        assert result is not None and result.closed == 1
        assert await tracking_store.virtual_book.get_positions(sid) == []
        session = await tracking_store.get_session(sid)
        assert session is not None and session.status == SessionStatus.STOPPED

    async def test_close_failure_reports_symbol(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        manager = _make_manager(settings, tracking_store)
        sid = await seed_stopped_session(tracking_store, positions={"AAPL": "10", "MSFT": "5"})
        broker = cast(AsyncMock, manager._get_reconcile_brokers()[BrokerName.ALPACA])

        async def _close(symbol: str, qty: Decimal, **kw: Any) -> BrokerOrderInfo:
            if symbol == "MSFT":
                raise RuntimeError("broker rejected close")
            return close_receipt(symbol, qty, **kw)

        broker.close_position = AsyncMock(side_effect=_close)

        with patch(self._RECON, new_callable=AsyncMock) as recon:
            result = await manager.liquidate_session(sid)

        assert result is not None
        assert result.closed == 1
        assert result.close_failed == {"MSFT": ""}
        assert recon.await_count == 2
        session = await tracking_store.get_session(sid)
        assert session is not None and session.status == SessionStatus.STOPPED

    @pytest.mark.parametrize(
        ("market", "status", "body", "reason"),
        [
            pytest.param(MarketType.STOCKS, 403, _WASH_TRADE_BODY, _WASH_TRADE, id="alpaca"),
            pytest.param(
                MarketType.PREDICTION,
                409,
                '{"error":{"code":"market_closed","message":"market closed"}}',
                "market closed",
                id="kalshi",
            ),
            pytest.param(MarketType.STOCKS, 422, "unprocessable", "", id="no-message"),
            pytest.param(
                MarketType.STOCKS,
                500,
                '{"code":50010000,"message":"internal server error occurred"}',
                None,
                id="server-error",
            ),
        ],
    )
    async def test_a_refused_close_carries_the_brokers_message(
        self,
        settings: Settings,
        tracking_store: TrackingStore,
        market: MarketType,
        status: int,
        body: str,
        reason: str | None,
    ) -> None:
        """A close the broker refuses comes back with the message its error body gives,
        through either broker's adapter and client; the body's codes, ids and figures stay
        out. A body with no message gives none, and a server error, which may have placed
        the close, is no refusal: its outcome is unknown."""
        manager = _make_manager(settings, tracking_store)
        refusal = httpx.Response(status, text=body)
        adapter: AlpacaBroker | KalshiBroker
        if market is MarketType.PREDICTION:
            symbol, name = "KXEXAMPLE-27JAN01-T1:yes", BrokerName.KALSHI
            sid = await seed_stopped_session(tracking_store, market=market)
            await seed_bought(tracking_store, sid, symbol, "2", "0.30")
            market_row = mock_response(json_data={"market": {"ticker": "KXEXAMPLE-27JAN01-T1"}})
            adapter = kalshi_broker_over(
                KalshiRoutes(
                    {
                        "/markets/KXEXAMPLE-27JAN01-T1": market_row,
                        "/portfolio/events/orders": refusal,
                    }
                )
            )
        else:
            symbol, name = "AAPL", BrokerName.ALPACA
            sid = await seed_stopped_session(tracking_store, positions={symbol: "10"})
            adapter = alpaca_broker_over(lambda _: refusal)
        broker = cast(AsyncMock, manager._get_reconcile_brokers()[name])
        broker.close_position = AsyncMock(side_effect=adapter.close_position)

        with patch(self._RECON, new_callable=AsyncMock):
            result = await manager.liquidate_session(sid)

        assert result == LiquidationResult(
            closed=0, cancel_failed=[], close_failed={symbol: reason}
        )

    @pytest.mark.parametrize(
        ("error", "reason"),
        [
            pytest.param(httpx.ReadTimeout, None, id="no-answer"),
            pytest.param(httpx.RemoteProtocolError, None, id="dropped"),
            pytest.param(httpx.ConnectError, "", id="never-connected"),
        ],
    )
    async def test_a_close_that_got_no_answer_may_have_gone_through(
        self,
        settings: Settings,
        tracking_store: TrackingStore,
        error: type[httpx.TransportError],
        reason: str | None,
    ) -> None:
        """A connection lost once open leaves the close's outcome unknown; one that never
        opened sent nothing, so that close failed."""
        manager = _make_manager(settings, tracking_store)
        sid = await seed_stopped_session(tracking_store, positions={"AAPL": "10"})

        def answer(request: httpx.Request) -> httpx.Response:
            raise error("", request=request)

        adapter = alpaca_broker_over(answer)
        broker = cast(AsyncMock, manager._get_reconcile_brokers()[BrokerName.ALPACA])
        broker.close_position = AsyncMock(side_effect=adapter.close_position)

        with patch(self._RECON, new_callable=AsyncMock):
            result = await manager.liquidate_session(sid)

        assert result == LiquidationResult(
            closed=0, cancel_failed=[], close_failed={"AAPL": reason}
        )

    async def test_failed_close_the_reconcile_flattens_is_not_reported(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        """Reconciliation runs even when every close fails — a close can fail because
        its market settled, and booking that leaves nothing to report."""
        manager = _make_manager(settings, tracking_store)
        sid = await seed_stopped_session(tracking_store, positions={"AAPL": "10", "MSFT": "5"})
        broker = cast(AsyncMock, manager._get_reconcile_brokers()[BrokerName.ALPACA])
        broker.close_position = AsyncMock(side_effect=RuntimeError("market closed"))

        async def _settle(*_args: object, **_kwargs: object) -> None:
            if broker.close_position.await_count:
                await seed_position(tracking_store, sid, "MSFT", "0", "100.00", "0")

        with patch(self._RECON, side_effect=_settle) as recon:
            result = await manager.liquidate_session(sid)

        assert result == LiquidationResult(closed=1, cancel_failed=[], close_failed={"AAPL": ""})
        assert recon.await_count == 2

    async def test_cancel_failure_skips_close(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        """A failed order-cancel aborts before closing — no oversell risk, and no
        final snapshot since nothing was closed."""
        manager = _make_manager(settings, tracking_store)
        sid, prior_id = await self._seed_noop_with_basis(tracking_store, positions={"AAPL": "10"})
        await tracking_store.record_session_order(
            order_id="ord-1",
            client_order_id=f"ptr-{sid[:8]}-ord-1",
            session_id=sid,
            strategy_name="noop",
            symbol="AAPL",
            side="buy",
            qty=Decimal("5"),
            order_type="limit",
            limit_price=Decimal("150.00"),
        )
        broker = cast(AsyncMock, manager._get_reconcile_brokers()[BrokerName.ALPACA])
        broker.error_types = (RuntimeError,)
        broker.error_status_code = Mock(return_value=500)
        broker.cancel_order = AsyncMock(side_effect=RuntimeError("cancel boom"))

        with (
            patch(self._RECON, new_callable=AsyncMock) as recon,
            patch(self._BENCH, AsyncMock(return_value=None)),
        ):
            result = await manager.liquidate_session(sid)

        assert result == LiquidationResult(closed=0, cancel_failed=["AAPL"], close_failed={})
        broker.close_position.assert_not_awaited()
        recon.assert_not_awaited()
        assert await self._final_rows(tracking_store, sid, prior_id) == []

    # The final snapshot. The noop YAML says 15000 and the SPY default; the
    # session's last row recorded 10000 and QQQ, and the row must keep those.
    _BENCH = "printer.core.snapshot._fetch_benchmark_price"

    async def _seed_noop_with_basis(
        self, store: TrackingStore, positions: dict[str, str] | None = None
    ) -> tuple[str, str]:
        sid = await seed_stopped_session(store, strategy="noop", positions=positions)
        prior_id = await store.log_portfolio_snapshot(
            None,
            Decimal("10000"),
            Decimal("10000"),
            Decimal("0"),
            session_id=sid,
            capital_allocation=Decimal("10000"),
            benchmark_symbol="QQQ",
        )
        return sid, prior_id

    async def _final_rows(self, store: TrackingStore, sid: str, prior_id: str) -> list[object]:
        rows = await store.get_portfolio_snapshots(session_id=sid, limit=None)
        return [
            (r.total_pnl, r.equity, r.capital_allocation, r.benchmark_symbol)
            for r in rows
            if r.id != prior_id
        ]

    async def test_flat_book_gets_a_final_snapshot_on_its_recorded_basis(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        manager = _make_manager(settings, tracking_store)
        sid, prior_id = await self._seed_noop_with_basis(tracking_store)
        await seed_position(tracking_store, sid, "AAPL", "0", "100.00", "50")

        with patch(self._BENCH, AsyncMock(return_value=Decimal("480"))):
            result = await manager.liquidate_session(sid)

        assert result == LiquidationResult(closed=0, cancel_failed=[], close_failed={})
        assert await self._final_rows(tracking_store, sid, prior_id) == [
            (Decimal("50"), Decimal("10050"), Decimal("10000"), "QQQ")
        ]
        # It closed nothing, so it records no exit: the benchmark stays unpriced.
        rows = await tracking_store.get_portfolio_snapshots(session_id=sid, limit=None)
        assert [r.benchmark_price for r in rows if r.id != prior_id] == [None]

    async def test_closed_book_gets_a_final_snapshot(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        manager = _make_manager(settings, tracking_store)
        sid, prior_id = await self._seed_noop_with_basis(tracking_store, positions={"AAPL": "10"})

        broker = cast(AsyncMock, manager._get_reconcile_brokers()[BrokerName.ALPACA])

        async def _flatten(*_args: object, **_kwargs: object) -> None:
            if broker.close_position.await_count:
                await seed_position(tracking_store, sid, "AAPL", "0", "100.00", "50")

        with (
            patch(self._RECON, side_effect=_flatten),
            patch(self._BENCH, AsyncMock(return_value=None)),
        ):
            result = await manager.liquidate_session(sid)

        assert result == LiquidationResult(closed=1, cancel_failed=[], close_failed={})
        assert await self._final_rows(tracking_store, sid, prior_id) == [
            (Decimal("50"), Decimal("10050"), Decimal("10000"), "QQQ")
        ]

    async def test_snapshot_loop_catches_a_book_that_went_flat_later(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        """A close that fills after the last snapshot (here: after liquidation)
        still gets its final row on the next stopped-session pass."""
        manager = _make_manager(settings, tracking_store)
        sid, prior_id = await self._seed_noop_with_basis(tracking_store)
        await seed_position(tracking_store, sid, "AAPL", "0", "100.00", "50")
        log = structlog.get_logger()

        with patch(self._BENCH, AsyncMock(return_value=None)):
            await manager._snapshot_stopped_sessions(set(), log)
            await manager._snapshot_stopped_sessions(set(), log)  # nothing new to write

        assert await self._final_rows(tracking_store, sid, prior_id) == [
            (Decimal("50"), Decimal("10050"), Decimal("10000"), "QQQ")
        ]

    @pytest.mark.parametrize("found_flat", [False, True], ids=["closed", "found-flat"])
    async def test_liquidation_final_snapshot_is_priced(
        self, settings: Settings, tracking_store: TrackingStore, found_flat: bool
    ):
        """The liquidation's final row records an exit from a book exposed until then,
        whether its closes flattened the book or its first pass found it flat."""
        manager = _make_manager(settings, tracking_store)
        sid, prior_id = await self._seed_noop_with_basis(tracking_store, positions={"AAPL": "10"})

        broker = cast(AsyncMock, manager._get_reconcile_brokers()[BrokerName.ALPACA])

        async def _flatten(*_args: object, **_kwargs: object) -> None:
            if found_flat or broker.close_position.await_count:
                await seed_position(tracking_store, sid, "AAPL", "0", "100.00", "50")

        with (
            patch(self._RECON, side_effect=_flatten),
            patch(self._BENCH, AsyncMock(return_value=Decimal("480"))),
        ):
            await manager.liquidate_session(sid)

        rows = await tracking_store.get_portfolio_snapshots(session_id=sid, limit=None)
        [final] = [r for r in rows if r.id != prior_id]
        assert (final.benchmark_symbol, final.benchmark_price) == ("QQQ", Decimal("480"))

    async def test_snapshot_loop_leaves_a_flat_book_unpriced(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        """A stopped book holding nothing has no benchmark exposure, so a later
        row (a late fill, a dividend credit) mustn't price the stopped period."""
        manager = _make_manager(settings, tracking_store)
        sid, prior_id = await self._seed_noop_with_basis(tracking_store)
        await seed_position(tracking_store, sid, "AAPL", "0", "100.00", "50")
        bench = AsyncMock(return_value=Decimal("480"))

        with patch(self._BENCH, bench):
            await manager._snapshot_stopped_sessions(set(), structlog.get_logger())

        bench.assert_not_awaited()
        rows = await tracking_store.get_portfolio_snapshots(session_id=sid, limit=None)
        [final] = [r for r in rows if r.id != prior_id]
        assert (final.total_pnl, final.benchmark_symbol, final.benchmark_price) == (
            Decimal("50"),
            "QQQ",
            None,
        )

    async def test_a_stopped_book_still_holding_prices_its_benchmark(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        manager = _make_manager(settings, tracking_store)
        sid = await seed_stopped_session(tracking_store, strategy="noop", positions={"AAPL": "10"})
        session = await tracking_store.get_session(sid)
        assert session is not None

        with patch("printer.core.manager.snapshot_portfolio", AsyncMock()) as snap:
            await manager._snapshot_stopped(session, structlog.get_logger())

        [call] = snap.await_args_list
        assert call.kwargs["price_benchmark"] is True

    async def test_second_liquidation_while_one_runs_is_refused(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        """A retry mid-liquidation would re-read the unbooked book and close twice."""
        from printer.core.manager import LiquidationInProgressError

        manager = _make_manager(settings, tracking_store)
        sid = await seed_stopped_session(tracking_store, positions={"AAPL": "10"})
        broker = cast(AsyncMock, manager._get_reconcile_brokers()[BrokerName.ALPACA])
        closing = asyncio.Event()
        release = asyncio.Event()

        async def _slow_close(symbol: str, qty: Decimal, **kw: Any) -> BrokerOrderInfo:
            closing.set()
            await release.wait()
            return close_receipt(symbol, qty, **kw)

        broker.close_position = AsyncMock(side_effect=_slow_close)

        with patch(self._RECON, new_callable=AsyncMock):
            first = asyncio.create_task(manager.liquidate_session(sid))
            await closing.wait()
            with pytest.raises(LiquidationInProgressError):
                await manager.liquidate_session(sid)
            with pytest.raises(LiquidationInProgressError):
                await manager.delete_session(sid)
            with pytest.raises(ValueError, match="has a liquidation in progress"):
                await manager.resume_session(sid)
            release.set()
            assert (await first) is not None

            # Released once done: a later liquidation runs normally, with nothing to send
            # since the first close filled.
            assert await manager.liquidate_session(sid) is not None
        assert broker.close_position.await_count == 1


def _grouped(events: list[str]) -> list[object]:
    """*events* with each run of closes between two reconcile passes as one set."""
    out: list[object] = []
    for event in events:
        if event in ("full", "fast"):
            out.append(event)
        elif out and isinstance(out[-1], set):
            out[-1].add(event)
        else:
            out.append({event})
    return out


@pytest.mark.usefixtures("wait_clock")
class TestLiquidateCoveredShorts:
    """A long option is sold only once the book shows its side's short bought back."""

    _RECON = "printer.core.reconciliation.run_reconciliation"
    _SETTLE = "printer.core.manager._SETTLE_SECONDS"
    _REFUSAL = "options market orders are only allowed during market hours"

    async def _liquidate(
        self,
        manager: StrategyManager,
        store: TrackingStore,
        sid: str,
        *,
        found: dict[str, str] | None = None,
        bookings: list[dict[str, str]] | None = None,
        refused: frozenset[str] = frozenset(),
        filled: frozenset[str] = frozenset(),
        wait: float = 0.3,
        delete: bool = False,
    ) -> tuple[LiquidationResult | None, list[object]]:
        """Liquidate (or delete) *sid*. The broker refuses each close of *refused*
        (``_REFUSAL``), each of *filled* comes back filled and every other accepted. The
        full pass before the closes books *found*, and each pass after it the next of
        *bookings*, marking a symbol's working orders filled once it books it flat. Returns
        the outcome, and the closes and passes after that first pass, in order."""
        events: list[str] = []
        pending = [found or {}, *(bookings or [])]

        async def reconcile(*_a: object, full: bool, **_kw: object) -> None:
            events.append("full" if full else "fast")
            for symbol, qty in (pending.pop(0) if pending else {}).items():
                await seed_position(store, sid, symbol, qty, "1.00", "0")
                if Decimal(qty) == 0:
                    for row in await store.get_session_orders(
                        sid, open_only=True, symbols=[symbol]
                    ):
                        await store.virtual_book.record_order_status(row.order_id, "filled")

        async def close(symbol: str, qty: Decimal, **kw: Any) -> BrokerOrderInfo:
            events.append(symbol)
            if symbol in refused:
                raise AlpacaAPIError(422, f'{{"code":42210000,"message":"{self._REFUSAL}"}}')
            return close_receipt(symbol, qty, filled=symbol in filled, **kw)

        broker = cast(AsyncMock, manager._get_reconcile_brokers()[BrokerName.ALPACA])
        broker.close_position = AsyncMock(side_effect=close)
        with patch(self._RECON, side_effect=reconcile), patch(self._SETTLE, wait):
            run = manager.delete_session if delete else manager.liquidate_session
            result = await run(sid)
        assert events[0] == "full"
        return result, _grouped(events[1:])

    async def _spread(self, store: TrackingStore, book: dict[str, str]) -> str:
        return await seed_stopped_session(store, positions=book, market=MarketType.OPTIONS)

    async def test_the_long_goes_once_the_buy_back_is_booked(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        manager = _make_manager(settings, tracking_store)
        sid = await self._spread(tracking_store, {P55: "1", P54: "-1"})

        result, events = await self._liquidate(
            manager, tracking_store, sid, bookings=[{P54: "0"}, {P55: "0"}], wait=1.5
        )

        assert result == LiquidationResult(closed=2, cancel_failed=[], close_failed={})
        # The buy-back is recorded at the send and a fast pass books its fill; the long
        # goes then, and the next fast pass books it.
        assert events == [{P54}, "fast", {P55}, "fast", "full"]
        assert await tracking_store.virtual_book.get_positions(sid) == []

    async def test_both_longs_of_a_side_go_once_its_short_is_gone(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        manager = _make_manager(settings, tracking_store)
        sid = await self._spread(tracking_store, {P55: "1", P56: "1", P54: "-1"})

        result, events = await self._liquidate(manager, tracking_store, sid, bookings=[{P54: "0"}])

        assert result is not None and (result.closed, result.held) == (3, [])
        assert events == [{P54}, "fast", {P55, P56}, "full"]

    @pytest.mark.parametrize(
        ("book", "bookings", "events", "held"),
        [
            pytest.param({P55: "1", P54: "-1"}, [], [{P54}, "fast"], [P55], id="unbooked"),
            # Another put long, on another expiry, is sold at once and stays unbooked:
            # it never counts as cover for the side that waits.
            pytest.param(
                {P55: "1", P56: "1", P54: "-1", _occ("P", 55, expiry="270220"): "1"},
                [],
                [{P54, _occ("P", 55, expiry="270220")}, "fast"],
                [P55, P56],
                id="another-sale-unbooked",
            ),
            pytest.param(
                {P55: "2", P54: "-2"}, [{P54: "-1"}], [{P54}, "fast"], [P55], id="part-filled"
            ),
            pytest.param(
                {P55: "1", P56: "1", P54: "-1", P53: "-1"},
                [{P54: "0"}],
                [{P54, P53}, "fast"],
                [P55, P56],
                id="two-spreads-one-booked",
            ),
            pytest.param(
                {P50: "1", P55: "-1", C65: "-1", C70: "1"},
                [{C65: "0"}],
                [{P55, C65}, "fast", {C70}],
                [P50],
                id="condor-one-side-stuck",
            ),
        ],
    )
    async def test_a_long_waits_while_its_side_holds_a_short(
        self,
        settings: Settings,
        tracking_store: TrackingStore,
        book: dict[str, str],
        bookings: list[dict[str, str]],
        events: list[object],
        held: list[str],
    ) -> None:
        manager = _make_manager(settings, tracking_store)
        sid = await self._spread(tracking_store, book)

        with structlog.testing.capture_logs() as logs:
            result, seen = await self._liquidate(manager, tracking_store, sid, bookings=bookings)

        assert result is not None and result.held == held
        assert seen == [*events, "full"]
        [line] = [e for e in logs if e["event"] == "session_liquidated"]
        assert line["held"] == held

    async def test_a_refused_buy_back_keeps_the_long_without_waiting(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        manager = _make_manager(settings, tracking_store)
        sid = await self._spread(tracking_store, {P55: "1", P54: "-1"})

        result, events = await self._liquidate(
            manager, tracking_store, sid, refused=frozenset({P54}), wait=5.0
        )

        assert result == LiquidationResult(
            closed=0, cancel_failed=[], close_failed={P54: self._REFUSAL}, held=[P55]
        )
        assert events == [{P54}, "full"]

    async def test_a_freed_long_whose_sale_is_refused_is_reported(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        manager = _make_manager(settings, tracking_store)
        sid = await self._spread(tracking_store, {P55: "1", P54: "-1"})

        result, events = await self._liquidate(
            manager, tracking_store, sid, bookings=[{P54: "0"}], refused=frozenset({P55})
        )

        assert result == LiquidationResult(
            closed=1, cancel_failed=[], close_failed={P55: self._REFUSAL}
        )
        assert events == [{P54}, "fast", {P55}, "full"]

    async def test_a_refused_close_is_still_reported_once_a_freed_long_is_sold(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        manager = _make_manager(settings, tracking_store)
        sid = await self._spread(tracking_store, {"AAPL": "10", P55: "1", P54: "-1"})

        result, events = await self._liquidate(
            manager,
            tracking_store,
            sid,
            bookings=[{P54: "0"}, {P55: "0"}],
            refused=frozenset({"AAPL"}),
        )

        assert result == LiquidationResult(
            closed=2, cancel_failed=[], close_failed={"AAPL": self._REFUSAL}
        )
        assert events == [{"AAPL", P54}, "fast", {P55}, "full"]

    async def test_a_freed_long_unread_since_its_orders_cancel_is_not_sold(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        """The agent's own sale of the long is cancelled and every pass fails. The short's
        buy-back fills at once, which frees the long, but its sale may have filled first."""
        manager = _make_manager(settings, tracking_store)
        sid = await self._spread(tracking_store, {P55: "1", P54: "-1"})
        await tracking_store.record_session_order(
            order_id="sale",
            client_order_id=f"ptr-{sid[:8]}-sale",
            session_id=sid,
            strategy_name="test-strategy",
            symbol=P55,
            side="sell",
            qty=Decimal("1"),
            order_type="limit",
            limit_price=Decimal("2.00"),
        )
        broker = cast(AsyncMock, manager._get_reconcile_brokers()[BrokerName.ALPACA])

        with (
            patch(self._RECON, side_effect=AlpacaAPIError(503, "service unavailable")),
            patch(self._SETTLE, 0.1),
        ):
            result = await manager.liquidate_session(sid)

        assert result == LiquidationResult(
            closed=1,
            cancel_failed=[],
            close_failed={},
            left_open={P55: Decimal("1")},
            left_unread=[P55],
        )
        assert [c.args[0] for c in broker.close_position.await_args_list] == [P54]

    async def test_a_long_the_full_pass_settles_costs_no_wait(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        """The morning after expiry: the buy-back is refused, and the full pass settles
        both legs."""
        manager = _make_manager(settings, tracking_store)
        sid = await self._spread(tracking_store, {P55: "1", P54: "-1"})

        result, events = await self._liquidate(
            manager,
            tracking_store,
            sid,
            bookings=[{P54: "0", P55: "0"}],
            refused=frozenset({P54}),
            wait=5.0,
        )

        assert result == LiquidationResult(closed=1, cancel_failed=[], close_failed={})
        assert events == [{P54}, "full"]

    async def test_a_long_that_leaves_the_book_unsold_is_not_counted_as_sent(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        """The agent's own sale of the long fills while the long waits for its short."""
        manager = _make_manager(settings, tracking_store)
        sid = await self._spread(tracking_store, {P55: "1", P54: "-1"})

        result, events = await self._liquidate(
            manager, tracking_store, sid, bookings=[{P54: "0", P55: "0"}]
        )

        assert result == LiquidationResult(closed=1, cancel_failed=[], close_failed={})
        assert events == [{P54}, "fast", "full"]

    @pytest.mark.parametrize(
        ("filled", "events"),
        [
            pytest.param(True, [{"AAPL", "MSFT", P55}, "full"], id="filled-at-the-receipt"),
            pytest.param(False, [{"AAPL", "MSFT", P55}, "fast", "full"], id="booked-by-a-pass"),
        ],
    )
    async def test_a_book_with_no_short_option_waits_only_for_its_closes(
        self,
        settings: Settings,
        tracking_store: TrackingStore,
        filled: bool,
        events: list[object],
    ) -> None:
        manager = _make_manager(settings, tracking_store)
        book = {"AAPL": "10", "MSFT": "-5", P55: "1"}
        sid = await seed_stopped_session(tracking_store, positions=book)

        result, seen = await self._liquidate(
            manager,
            tracking_store,
            sid,
            bookings=[] if filled else [dict.fromkeys(book, "0")],
            filled=frozenset(book) if filled else frozenset(),
            wait=5.0,
        )

        assert result == LiquidationResult(closed=3, cancel_failed=[], close_failed={})
        assert seen == events

    @pytest.mark.parametrize("filled", [True, False], ids=["filled-since", "still-working"])
    async def test_liquidating_again_after_a_kept_long(
        self, settings: Settings, tracking_store: TrackingStore, filled: bool
    ) -> None:
        """The re-run the refusal asks for. The buy-back's row is still open, and it is
        left in place: if it filled since, the pass before the closes books the fill, so
        the long goes at once; if not, nothing is sent and the long is kept again."""
        manager = _make_manager(settings, tracking_store)
        sid = await self._spread(tracking_store, {P55: "1", P54: "-1"})
        await tracking_store.record_session_order(
            order_id="buy-back",
            client_order_id=f"ptr-{sid[:8]}-buy-back",
            session_id=sid,
            strategy_name="test-strategy",
            symbol=P54,
            side="buy",
            qty=Decimal("1"),
        )
        broker = cast(AsyncMock, manager._get_reconcile_brokers()[BrokerName.ALPACA])

        result, events = await self._liquidate(
            manager,
            tracking_store,
            sid,
            found={P54: "0"} if filled else {},
            filled=frozenset({P55}),
        )

        broker.cancel_order.assert_not_awaited()
        if filled:
            assert result == LiquidationResult(closed=1, cancel_failed=[], close_failed={})
            assert events == [{P55}, "full"]
        else:
            assert result == LiquidationResult(
                closed=0,
                cancel_failed=[],
                close_failed={},
                held=[P55],
                left_open={P54: Decimal("-1")},
                left_working=[P54],
            )
            assert events == ["fast", "full"]

    async def test_a_working_buy_back_frees_the_long_once_it_fills(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        """Through the real reconcile passes: the first liquidation's buy-back works and
        the long is kept; the repeat leaves the buy-back in place, and once a pass of its
        wait books the fill the long goes."""
        manager = _make_manager(settings, tracking_store)
        long, short = _occ("P", 55, expiry="351221"), _occ("P", 54, expiry="351221")
        sid = await self._spread(tracking_store, {long: "1", short: "-1"})
        venue = _Venue(manager, {long: "1", short: "-1"})

        with patch(self._SETTLE, 0.3):
            first = await manager.liquidate_session(sid)
        [buy_back] = venue.placed
        # The repeat's pass before the closes still shows it working; the next books it,
        # and the one after, the long's sale.
        venue.fill(buy_back.id, after=2)
        venue.fills_after = 1
        with patch(self._SETTLE, 1.5):
            again = await manager.liquidate_session(sid)

        assert first is not None
        assert (first.closed, first.held, first.left_working) == (1, [long], [short])
        assert again == LiquidationResult(closed=1, cancel_failed=[], close_failed={})
        assert [o.symbol for o in venue.placed] == [short, long]
        assert venue.cancels == []
        assert await tracking_store.virtual_book.get_positions(sid) == []

    async def test_the_real_passes_book_the_buy_back_before_the_long_goes(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        """Through the real reconcile passes, with an order list that misses each close
        on its first read after it is sent: the buy-back's row, recorded from its
        receipt, is read by id and its fill booked by a fast pass, and only then does
        the long go."""
        manager = _make_manager(settings, tracking_store)
        long, short = _occ("P", 55, expiry="351221"), _occ("P", 54, expiry="351221")
        sid = await self._spread(tracking_store, {long: "1", short: "-1"})
        venue = _Venue(manager, {long: "1", short: "-1"}, fills_after=1)
        short_when_long_sent: list[Position | None] = []
        send = venue.adapter.close_position

        async def close(symbol: str, qty: Decimal, **kw: Any) -> BrokerOrderInfo:
            if symbol == long:
                book = tracking_store.virtual_book
                short_when_long_sent.append(await book.get_position(sid, short))
            return await send(symbol, qty, **kw)

        venue.broker.close_position = AsyncMock(side_effect=close)

        with patch(self._SETTLE, 1.5), structlog.testing.capture_logs() as logs:
            result = await manager.liquidate_session(sid)

        assert result == LiquidationResult(closed=2, cancel_failed=[], close_failed={})
        assert [o.symbol for o in venue.placed] == [short, long]
        assert short_when_long_sent == [None]
        assert await tracking_store.virtual_book.get_positions(sid) == []
        assert _bookkeeping(logs) == [
            "reconciliation_pass",
            "fill_recorded",
            "fill_recorded",
            "reconciliation_pass",
        ]

    async def test_a_liquidation_cancelled_mid_wait_leaves_the_long_unsent(
        self, settings: Settings, tracking_store: TrackingStore, wait_clock: _WaitClock
    ) -> None:
        manager = _make_manager(settings, tracking_store)
        long, short = _occ("P", 55, expiry="351221"), _occ("P", 54, expiry="351221")
        sid = await self._spread(tracking_store, {long: "1", short: "-1"})
        venue = _Venue(manager, {long: "1", short: "-1"})

        with patch(self._SETTLE, 5.0):
            task = asyncio.create_task(manager.liquidate_session(sid))
            wait_clock.during_sleep = lambda: wait_clock.now > 1.3 and task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        assert [o.symbol for o in venue.placed] == [short]
        [buy_back] = await tracking_store.get_session_orders(sid, open_only=True)
        assert buy_back.symbol == short
        assert manager._book_writes == {}

    @pytest.mark.parametrize("request_no", [1, 2, 3, 4])
    async def test_a_spread_filling_as_it_is_read_never_leaves_its_short_alone(
        self, tracking_store: TrackingStore, request_no: int
    ) -> None:
        """Its cancel accepted but not final, the spread fills just before the broker
        answers the *request_no*-th request after it. The account is never short with no
        long beside it: liquidation closes both legs or, the fill unread, neither."""
        long, short = _occ("P", 53, expiry="991231"), _occ("P", 54, expiry="991231")
        sid = await seed_session(tracking_store)
        alpaca = AlpacaOrders()
        alpaca.canceled_as = "pending_cancel"
        spread = await place_vertical(tracking_store, sid, alpaca, short=short, long=long, qty=1)
        await tracking_store.complete_session(
            sid, SessionStatus.STOPPED, reason=StopReason.GRACEFUL
        )
        since_cancel: list[str] = []
        uncovered: list[str] = []

        def before(method: str, path: str) -> None:
            if spread["status"] != "new":
                since_cancel.append(path)
                if len(since_cancel) == request_no:
                    alpaca.move(spread, "filled", 1)
            if alpaca.held[short] < 0 and alpaca.held[long] <= 0:
                uncovered.append(f"{method} {path}")

        alpaca.before = before
        manager = _make_manager(make_settings(), tracking_store, alpaca=alpaca.broker)

        with patch(self._SETTLE, 0.3):
            result = await manager.liquidate_session(sid)

        assert spread["status"] == "filled"
        assert uncovered == []
        book = await tracking_store.virtual_book.get_positions(sid)
        assert {p.symbol: p.qty for p in book} == alpaca.account
        assert result is not None and result.open_symbols == sorted(alpaca.account)

    async def test_delete_refuses_while_a_long_is_kept(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        """Deleting would wipe the rows of a long the broker still holds, and of the
        short whose buy-back hasn't filled."""
        manager = _make_manager(settings, tracking_store)
        sid = await self._spread(tracking_store, {P55: "1", P54: "-1"})

        result, _ = await self._liquidate(manager, tracking_store, sid, delete=True)

        assert result == LiquidationResult(
            closed=1,
            cancel_failed=[],
            close_failed={},
            held=[P55],
            left_open={P54: Decimal("-1")},
            left_working=[P54],
        )
        assert result.open_symbols == [P54, P55]
        assert await tracking_store.get_session(sid) is not None


_BOOKKEEPING = frozenset(
    {"fill_recorded", "reconciliation_pass", "orphaned_order_recovered", "position_drift"}
)


def _bookkeeping(logs: list[MutableMapping[str, Any]]) -> list[str]:
    """The fills booked, full passes, adoptions and drift lines in *logs*, in order."""
    return [e["event"] for e in logs if e["event"] in _BOOKKEEPING]


class _ListLag:
    """A venue's order list that misses an order on its first read after it is placed,
    as the venues' reads lag their writes; a read by id finds it at once."""

    def __init__(self) -> None:
        self._listed: set[str] = set()

    def read(self, ids: list[str]) -> list[str]:
        """The ids of *ids* this read of the list shows."""
        shown = [i for i in ids if i in self._listed]
        self._listed.update(ids)
        return shown


@dataclass
class _VenueOrder:
    order: Order
    filled: Decimal = ZERO
    ended: OrderStatus | None = None
    canceling: bool = False

    @property
    def status(self) -> OrderStatus:
        qty = self.order.qty or ZERO
        if self.filled >= qty:
            return OrderStatus.FILLED
        if self.ended is not None:
            return self.ended
        if self.canceling:
            return OrderStatus.PENDING_CANCEL
        return OrderStatus.PARTIALLY_FILLED if self.filled else OrderStatus.ACCEPTED

    @property
    def working(self) -> bool:
        return self.status not in TERMINAL_ORDER_STATUSES


class _Venue:
    """The stock broker behind a session, its clock counted in reads of its order
    list (one per reconcile pass). The account holds *shares*. Each close goes through
    the real adapter and is accepted with nothing filled; it fills whole *fills_after*
    list reads later, or only when told (``fill``). A cancel reads ``pending_cancel``
    for *cancel_lag* list reads, then ``canceled``, unless a fill lands first, and a
    cancel of an order already ended or canceling is refused (422). An order can end
    on its own (``end``). A sell the account's shares can't cover, less those sold and
    those working sells hold (pending cancels included), is refused (403). Its order
    list lags (``_ListLag``) unless *lag* is False, and the next *outages* reads of it
    fail. It leaves out the orders in ``unlisted``, whose next reads by id fail as many
    times as given there. While ``unpriced``, fills are reported without a price. It takes
    an order in a symbol of ``answers_lost`` and answers with a server error."""

    def __init__(
        self,
        manager: StrategyManager,
        shares: Mapping[str, str],
        *,
        cancel_lag: int = 0,
        fills_after: int | None = None,
        lag: bool = True,
    ) -> None:
        self.broker = cast(AsyncMock, manager._get_reconcile_brokers()[BrokerName.ALPACA])
        self.adapter = AlpacaBroker(make_settings())
        self.adapter._client = AsyncMock(**{"submit_order.side_effect": self._submit})  # type: ignore[assignment]
        self.shares = {symbol: Decimal(qty) for symbol, qty in shares.items()}
        self.cancel_lag, self.fills_after = cancel_lag, fills_after
        self.placed: list[Order] = []
        self.cancels: list[str] = []
        self.reads = self.outages = 0
        self.unlisted: dict[str, int] = {}
        self.unpriced = False
        self.answers_lost: frozenset[str] = frozenset()
        self._orders: dict[str, _VenueOrder] = {}
        self._due: list[tuple[int, Callable[[], None]]] = []
        self._lag = _ListLag() if lag else None
        self.broker.close_position = AsyncMock(side_effect=self.adapter.close_position)
        self.broker.cancel_order = AsyncMock(side_effect=self._cancel)
        self.broker.get_order = AsyncMock(side_effect=self._read_by_id)
        self.broker.get_orders_since = AsyncMock(side_effect=self._list)
        self.broker.get_positions = AsyncMock(side_effect=self._positions)
        self.broker.error_types = (AlpacaAPIError,)
        self.broker.error_status_code = lambda e: e.status_code

    async def seed(
        self,
        store: TrackingStore,
        sid: str,
        symbol: str,
        side: OrderSide,
        qty: str,
        *,
        status: str = "accepted",
        order_type: OrderType = OrderType.MARKET,
        recorded: bool = True,
    ) -> str:
        """An order of session *sid*, a market order by default, working at the venue and,
        unless *recorded* is False, in its book, recorded *status*; its id."""
        order_id = f"agent-{len(self._orders)}"
        if recorded:
            await store.record_session_order(
                order_id=order_id,
                client_order_id=f"ptr-{sid[:8]}-{order_id}",
                session_id=sid,
                strategy_name="test-strategy",
                symbol=symbol,
                side=side.value,
                qty=Decimal(qty),
                order_type=order_type.value,
                time_in_force=TimeInForce.DAY.value,
                status=status,
            )
        order = Order(
            id=order_id,
            client_order_id=f"ptr-{sid[:8]}-{order_id}",
            symbol=symbol,
            qty=Decimal(qty),
            filled_qty=ZERO,
            side=side,
            order_type=order_type,
            time_in_force=TimeInForce.DAY,
            status=OrderStatus.ACCEPTED,
        )
        self.placed.append(order)
        self._orders[order_id] = _VenueOrder(order)
        if status == OrderStatus.PENDING_CANCEL:
            self.request_cancel(order_id)
        return order_id

    def fill(self, order_id: str, qty: str | None = None, *, after: int = 0) -> None:
        """Fill *qty* of the order (all of it by default) *after* list reads."""

        def land() -> None:
            o = self._orders[order_id]
            if o.ended is None:
                o.filled = o.filled + Decimal(qty) if qty else o.order.qty or ZERO

        self._at(after, land)

    def end(self, order_id: str, status: OrderStatus, *, after: int = 0) -> None:
        """End the order unfilled at the venue (cancelled on the broker's site, expired,
        rejected) *after* list reads."""

        def land() -> None:
            o = self._orders[order_id]
            if o.working:
                o.ended, o.canceling = status, False

        self._at(after, land)

    def request_cancel(self, order_id: str) -> None:
        """Ask the venue to cancel the order, as the broker's site does."""
        self._settle()
        o = self._orders[order_id]
        if not o.working or o.canceling:
            raise AlpacaAPIError(422, '{"code":42210000,"message":"order is not cancelable"}')
        o.canceling = True
        self.end(order_id, OrderStatus.CANCELED, after=self.cancel_lag)

    def working(self) -> list[str]:
        """The ids of the orders still working at the venue."""
        self._settle()
        return [i for i, o in self._orders.items() if o.working]

    def _at(self, after: int, land: Callable[[], None]) -> None:
        self._due.append((self.reads + after, land))
        self._settle()

    def _settle(self) -> None:
        due = [land for at, land in self._due if at <= self.reads]
        self._due = [(at, land) for at, land in self._due if at > self.reads]
        for land in due:
            land()

    def _submit(self, request: OrderRequest) -> Order:
        self._settle()
        if request.side is OrderSide.SELL:
            held = sum(
                (
                    o.order.qty - o.filled
                    for o in self._orders.values()
                    if o.working
                    and o.order.symbol == request.symbol
                    and o.order.side is OrderSide.SELL
                    and o.order.qty is not None
                ),
                ZERO,
            )
            available = self.holding(request.symbol) - held
            if request.qty is not None and request.qty > available:
                raise AlpacaAPIError(
                    403,
                    f'{{"code":40310000,"held_for_orders":"{dec_str(held)}","message":'
                    f'"insufficient qty available for order (requested: {dec_str(request.qty)}, '
                    f'available: {dec_str(max(available, ZERO))})"}}',
                )
        receipt = alpaca_receipt(request)
        self.placed.append(receipt)
        self._orders[receipt.id] = _VenueOrder(receipt)
        if self.fills_after is not None:
            self.fill(receipt.id, after=self.fills_after)
        if request.symbol in self.answers_lost:
            raise AlpacaAPIError(504, "gateway timeout")
        return receipt

    async def _cancel(self, order_id: str, *, symbol: str) -> None:
        self.cancels.append(order_id)
        self.request_cancel(order_id)

    def holding(self, symbol: str) -> Decimal:
        """The account's quantity of *symbol* now."""
        net = self.shares.get(symbol, ZERO)
        for o in self._orders.values():
            if o.order.symbol == symbol:
                net += o.filled if o.order.side is OrderSide.BUY else -o.filled
        return net

    def _read(self, order_id: str) -> Order:
        self._settle()
        o = self._orders[order_id]
        return o.order.model_copy(
            update={
                "status": o.status,
                "filled_qty": o.filled,
                "filled_avg_price": Decimal("100") if o.filled and not self.unpriced else None,
            }
        )

    def _read_by_id(self, order_id: str) -> Order:
        if self.unlisted.get(order_id):
            self.unlisted[order_id] -= 1
            raise AlpacaAPIError(503, "service unavailable")
        return self._read(order_id)

    def _list(self, *_a: object, **_kw: object) -> list[Order]:
        if self.outages:
            self.outages -= 1
            raise AlpacaAPIError(503, "service unavailable")
        self.reads += 1
        self._settle()
        listed = [i for i in self._orders if i not in self.unlisted]
        return [self._read(i) for i in (self._lag.read(listed) if self._lag else listed)]

    def _positions(self) -> list[BrokerPosition]:
        self._settle()
        held = {symbol: self.holding(symbol) for symbol in self.shares}
        return [
            BrokerPosition(
                symbol=symbol,
                qty=qty,
                side=OrderSide.BUY if qty > 0 else OrderSide.SELL,
                market_value=qty * 100,
                cost_basis=qty * 100,
                unrealized_pnl=ZERO,
                current_price=Decimal("100"),
                avg_entry_price=Decimal("100"),
            )
            for symbol, qty in held.items()
            if qty
        ]


class _Kalshi:
    """The prediction exchange behind a session, holding *holdings*: each close goes
    through the real adapter and the client's receipt parsing and fills *fill* of its
    count (all of it by default) at a YES price of 0.40, its receipt priced unless
    *priced* is False; its order list lags (``_ListLag``) unless *lag* is False, and
    its positions are what the closes left."""

    def __init__(
        self,
        manager: StrategyManager,
        holdings: dict[str, str],
        *,
        fill: str | None = None,
        priced: bool = True,
        lag: bool = True,
    ) -> None:
        self.broker = cast(AsyncMock, manager._get_reconcile_brokers()[BrokerName.KALSHI])
        adapter = KalshiBroker(make_kalshi_settings(kalshi_private_key=kalshi_test_pem()))
        adapter._client = AsyncMock(**{"submit_order.side_effect": self._submit})  # type: ignore[assignment]
        self.placed: list[ContractOrder] = []
        self.holdings = {symbol: Decimal(qty) for symbol, qty in holdings.items()}
        self.fill, self._priced, self._lag = fill, priced, _ListLag() if lag else None
        self.broker.close_position = AsyncMock(side_effect=adapter.close_position)
        self.broker.get_order = AsyncMock(side_effect=self._read)
        self.broker.get_orders = AsyncMock(side_effect=self._orders)
        self.broker.get_positions = AsyncMock(side_effect=self._positions)
        self.broker.get_markets_by_tickers = AsyncMock(return_value={})

    def _submit(self, request: ContractOrderRequest) -> ContractOrder:
        filled = request.count if self.fill is None else Decimal(self.fill)
        self.holdings[vbook_symbol(request.ticker, request.side)] -= filled
        receipt = {
            "order_id": f"close-{len(self.placed)}",
            "fill_count": str(filled),
            "remaining_count": str(request.count - filled),
            "average_fill_price": "0.40",
            "average_fee_paid": "0.0100",
        }
        read = order_from_v2_receipt(request, receipt)
        self.placed.append(read.model_copy(update={"created_time": datetime.now(UTC)}))
        if self._priced:
            return read
        return order_from_v2_receipt(
            request, receipt | {"average_fill_price": None, "average_fee_paid": None}
        )

    def _read(self, order_id: str) -> ContractOrder:
        [order] = [o for o in self.placed if o.order_id == order_id]
        return order

    def _orders(self, **_kw: object) -> list[ContractOrder]:
        ids = [o.order_id for o in self.placed]
        return [self._read(i) for i in (self._lag.read(ids) if self._lag else ids)]

    def _positions(self) -> list[ContractPosition]:
        net: dict[str, Decimal] = {}
        for symbol, qty in self.holdings.items():
            ticker, side = parse_vbook_symbol(symbol)
            net[ticker] = net.get(ticker, ZERO) + (qty if side == ContractSide.YES else -qty)
        return [
            ContractPosition(ticker=t, yes_count=max(ZERO, n), no_count=max(ZERO, -n))
            for t, n in net.items()
            if n
        ]


@pytest.mark.usefixtures("wait_clock")
class TestLiquidationRecordsItsCloses:
    """Each close is booked from the broker's receipt the moment the broker accepts it,
    so the book shows what was sold when liquidation answers, however late the broker's
    order list catches up."""

    _SETTLE = "printer.core.manager._SETTLE_SECONDS"
    YES, NO = "KXEXAMPLE-27JAN01-T1:yes", "KXEXAMPLE-27JAN01-T2:no"

    async def _rest(self, store: TrackingStore, sid: str, symbol: str) -> None:
        """A resting limit sale of 10 of *symbol*, order ``resting``, in the session's book."""
        await store.record_session_order(
            order_id="resting",
            client_order_id=f"ptr-{sid[:8]}-resting",
            session_id=sid,
            strategy_name="test-strategy",
            symbol=symbol,
            side="sell",
            qty=Decimal("10"),
            order_type="limit",
            limit_price=Decimal("0.90"),
        )

    async def _contracts(self, store: TrackingStore, book: dict[str, str]) -> str:
        sid = await seed_stopped_session(store, market=MarketType.PREDICTION)
        for symbol, qty in book.items():
            await seed_bought(store, sid, symbol, qty, "0.30")
        return sid

    async def _close_fills(self, store: TrackingStore, sid: str, ids: list[str]) -> list[str]:
        fills = await store.get_fill_events(sid, limit=100)
        return sorted(f.order_id for f in fills if f.order_id in ids)

    async def test_a_close_filled_at_the_receipt_is_booked_once(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        """The exchange's order list misses both closes when the liquidation's full pass
        reads it; their rows are already booked, so it books nothing and sees no drift.
        Nor does a later full pass, whose list shows them."""
        manager = _make_manager(settings, tracking_store)
        book = {self.YES: "1", self.NO: "1"}
        sid = await self._contracts(tracking_store, book)
        venue = _Kalshi(manager, book)

        with structlog.testing.capture_logs() as logs:
            result = await manager.liquidate_session(sid)
            flat_on_answer = await tracking_store.virtual_book.get_positions(sid) == []
            await run_reconciliation(
                tracking_store,
                settings,
                structlog.get_logger(),
                brokers=manager._get_reconcile_brokers(),
                session_ids={sid},
            )

        assert result == LiquidationResult(closed=2, cancel_failed=[], close_failed={})
        assert flat_on_answer
        ids = [o.order_id for o in venue.placed]
        assert await self._close_fills(tracking_store, sid, ids) == sorted(ids)
        fills = {
            f.symbol: (f.fill_price, f.fee)
            for f in await tracking_store.get_fill_events(sid, limit=100)
            if f.order_id in ids
        }
        assert fills == {
            self.YES: (Decimal("0.40"), Decimal("0.0100")),
            self.NO: (Decimal("0.60"), Decimal("0.0100")),
        }
        assert await tracking_store.virtual_book.get_total_realized_pnl(sid) == Decimal("0.38")
        assert _bookkeeping(logs) == [
            "reconciliation_pass",
            "fill_recorded",
            "fill_recorded",
            "reconciliation_pass",
            "reconciliation_pass",
        ]
        assert await tracking_store.virtual_book.get_positions(sid) == []

    # A session keeps the market it started with. If its strategy's file moved to the other
    # broker since, it can hold a position there, which no pass of its own reads.

    @pytest.mark.parametrize("resting", [False, True], ids=["no-order", "order-cancelled"])
    async def test_a_contract_held_by_a_session_begun_on_stocks_is_closed(
        self, settings: Settings, tracking_store: TrackingStore, resting: bool
    ) -> None:
        """The cancel and the close go to the exchange. Its answer to the cancel says all
        of the order is gone, so nothing is left to read."""
        manager = _make_manager(settings, tracking_store)
        sid = await seed_stopped_session(tracking_store, market=MarketType.STOCKS)
        await seed_bought(tracking_store, sid, self.YES, "10", "0.30")
        exchange = _Kalshi(manager, {self.YES: "10"})
        exchange.broker.cancel_order = AsyncMock(return_value=Decimal("10"))
        if resting:
            await self._rest(tracking_store, sid, self.YES)

        with patch(self._SETTLE, 0.3):
            result = await manager.liquidate_session(sid)

        assert result == LiquidationResult(closed=1, cancel_failed=[], close_failed={})
        assert exchange.broker.cancel_order.await_count == int(resting)
        assert [o.filled_count for o in exchange.placed] == [Decimal("10")]
        assert await tracking_store.virtual_book.get_positions(sid) == []

    async def test_shares_held_by_a_session_begun_on_contracts_are_closed(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        manager = _make_manager(settings, tracking_store)
        sid = await self._contracts(tracking_store, {"AAPL": "10"})
        venue = _Venue(manager, {"AAPL": "10"})

        with patch(self._SETTLE, 0.3):
            result = await manager.liquidate_session(sid)

        assert result == LiquidationResult(
            closed=1, cancel_failed=[], close_failed={}, left_open=_TEN, left_working=["AAPL"]
        )
        assert [(o.symbol, o.qty) for o in venue.placed] == [("AAPL", Decimal("10"))]

    async def test_the_other_brokers_pass_is_no_read_of_a_cancelled_order(
        self,
        settings: Settings,
        tracking_store: TrackingStore,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """4 of the resting 10 had filled, unbooked, when the cancel landed. The pass asks
        the stock broker for the exchange's order, and it has none: that is no read of the
        order, so no close goes out."""
        monkeypatch.setattr("printer.support.retry.ORDER_READ_LAG_GRACE", timedelta(0))
        manager = _make_manager(settings, tracking_store)
        sid = await seed_stopped_session(tracking_store, market=MarketType.STOCKS)
        await seed_bought(tracking_store, sid, self.YES, "10", "0.30")
        exchange = _Kalshi(manager, {self.YES: "6"})
        exchange.broker.cancel_order = AsyncMock(return_value=Decimal("6"))
        await self._rest(tracking_store, sid, self.YES)
        stocks = cast(AsyncMock, manager._get_reconcile_brokers()[BrokerName.ALPACA])
        stocks.get_order = AsyncMock(side_effect=AlpacaAPIError(404, "order not found"))

        with patch(self._SETTLE, 0.3):
            result = await manager.liquidate_session(sid)

        assert result == LiquidationResult(
            closed=0,
            cancel_failed=[],
            close_failed={},
            left_open={self.YES: Decimal("10")},
            left_unread=[self.YES],
        )
        assert exchange.placed == []

    @pytest.mark.parametrize("cancelled", ["10", "6"], ids=["all-of-it", "the-rest"])
    async def test_a_cancel_the_exchange_confirms_needs_no_read(
        self, settings: Settings, tracking_store: TrackingStore, cancelled: str
    ) -> None:
        """The exchange answers the cancel of a resting sale of 10 with how much it
        cancelled, and its order list can't be read. All 10 cancelled, the order is ended
        and the position is closed. With 4 filled and unbooked, no close goes out until a
        pass books them."""
        manager = _make_manager(settings, tracking_store)
        sid = await self._contracts(tracking_store, {self.YES: "10"})
        exchange = _Kalshi(manager, {self.YES: cancelled}, lag=False)
        await self._rest(tracking_store, sid, self.YES)
        filled = Decimal("10") - Decimal(cancelled)
        exchange.placed.append(
            ContractOrder(
                order_id="resting",
                status=ContractOrderStatus.CANCELED,
                filled_count=filled,
                outcome_side=ContractSide.NO,
                taker_fill_cost=filled * Decimal("0.10"),
            )
        )
        read = exchange.broker.get_orders.side_effect
        exchange.broker.get_orders = AsyncMock(side_effect=KalshiAPIError(503, "unavailable"))
        exchange.broker.cancel_order = AsyncMock(return_value=Decimal(cancelled))

        with patch(self._SETTLE, 0.3):
            result = await manager.liquidate_session(sid)
            closes = [o.filled_count for o in exchange.placed[1:]]
            exchange.broker.get_orders = AsyncMock(side_effect=read)
            again = await manager.liquidate_session(sid)

        if filled:
            assert (closes, result) == (
                [],
                LiquidationResult(
                    closed=0,
                    cancel_failed=[],
                    close_failed={},
                    left_open={self.YES: Decimal("10")},
                    left_unread=[self.YES],
                ),
            )
            assert again == LiquidationResult(closed=1, cancel_failed=[], close_failed={})
        else:
            assert closes == [Decimal("10")]
            assert result == LiquidationResult(closed=1, cancel_failed=[], close_failed={})
        assert exchange.holdings[self.YES] == ZERO
        assert await tracking_store.virtual_book.get_positions(sid) == []

    @pytest.mark.parametrize("then", ["liquidate", "delete"])
    async def test_straight_after_a_liquidation_nothing_more_is_sent(
        self, settings: Settings, tracking_store: TrackingStore, then: str
    ) -> None:
        """A second liquidate sends no order, and a delete deletes."""
        manager = _make_manager(settings, tracking_store)
        book = {self.YES: "1", self.NO: "1"}
        sid = await self._contracts(tracking_store, book)
        venue = _Kalshi(manager, book)

        await manager.liquidate_session(sid)
        run = manager.delete_session if then == "delete" else manager.liquidate_session
        result = await run(sid)

        assert result == LiquidationResult(closed=0, cancel_failed=[], close_failed={})
        assert len(venue.placed) == 2
        assert (await tracking_store.get_session(sid) is None) is (then == "delete")

    async def test_an_unpriced_fill_is_booked_once_by_a_pass(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        """A receipt that reports a fill without its price leaves the close working
        until a read prices it."""
        manager = _make_manager(settings, tracking_store)
        sid = await self._contracts(tracking_store, {self.YES: "1"})
        _Kalshi(manager, {self.YES: "1"}, priced=False)

        with patch(self._SETTLE, 0.5), structlog.testing.capture_logs() as logs:
            result = await manager.liquidate_session(sid)

        assert result == LiquidationResult(closed=1, cancel_failed=[], close_failed={})
        assert await tracking_store.virtual_book.get_positions(sid) == []
        assert await self._close_fills(tracking_store, sid, ["close-0"]) == ["close-0"]
        assert _bookkeeping(logs) == [
            "reconciliation_pass",
            "fill_recorded",
            "reconciliation_pass",
        ]

    @pytest.mark.parametrize(
        ("fill", "closed", "close_failed", "left"),
        [("1", 1, {}, "1"), ("0", 0, {YES: ""}, "2")],
        ids=["part", "nothing"],
    )
    async def test_a_close_that_fills_part_or_nothing(
        self,
        settings: Settings,
        tracking_store: TrackingStore,
        fill: str,
        closed: int,
        close_failed: dict[str, str],
        left: str,
    ) -> None:
        """What an immediate-or-cancel close can't fill stays held, its order final
        and shown, and the answer names it: a close that filled nothing as failed, the
        rest of one that filled part as left open. The next liquidation sends only that."""
        manager = _make_manager(settings, tracking_store)
        sid = await self._contracts(tracking_store, {self.YES: "2"})
        venue = _Kalshi(manager, {self.YES: "2"}, fill=fill)

        result = await manager.liquidate_session(sid)

        assert result == LiquidationResult(
            closed=closed,
            cancel_failed=[],
            close_failed=close_failed,
            left_open={} if close_failed else {self.YES: Decimal(left)},
        )
        [held] = await tracking_store.virtual_book.get_positions(sid)
        assert (held.symbol, held.qty) == (self.YES, Decimal(left))
        row = await tracking_store.get_session_order("close-0")
        assert row is not None and row.status == "canceled"

        venue.fill = None
        await manager.liquidate_session(sid)
        assert [o.count for o in venue.placed] == [Decimal("2"), Decimal(left)]
        assert await tracking_store.virtual_book.get_positions(sid) == []

    async def test_a_failed_save_alerts_and_the_full_pass_adopts_the_close(
        self,
        settings: Settings,
        tracking_store: TrackingStore,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        manager = _make_manager(settings, tracking_store)
        manager.alert_manager = alerts = Mock(spec=AlertManager)
        sid = await self._contracts(tracking_store, {self.YES: "1"})
        _Kalshi(manager, {self.YES: "1"}, lag=False)
        vbook = tracking_store.virtual_book
        record_order, saves = vbook.record_order, itertools.count()

        async def failing_twice(**fields: Any) -> None:
            if next(saves) < 2:
                raise sqlite3.OperationalError("database is locked")
            await record_order(**fields)

        monkeypatch.setattr(vbook, "record_order", failing_twice)

        with structlog.testing.capture_logs() as logs:
            result = await manager.liquidate_session(sid)

        assert result == LiquidationResult(closed=1, cancel_failed=[], close_failed={})
        [alert] = [
            c for c in alerts.send_nowait.call_args_list if c.args[0] is AlertEvent.ORDER_UNRECORDED
        ]
        assert "close-0" in alert.args[2]
        assert _bookkeeping(logs) == [
            "reconciliation_pass",
            "orphaned_order_recovered",
            "fill_recorded",
            "reconciliation_pass",
        ]
        assert await vbook.get_positions(sid) == []

    @pytest.mark.parametrize("delete", [False, True], ids=["liquidate", "delete"])
    async def test_a_close_filled_after_its_receipt_is_booked_by_a_fast_pass(
        self, settings: Settings, tracking_store: TrackingStore, delete: bool
    ) -> None:
        """The stock broker accepts a market close and fills it a moment later. Its
        row exists from the receipt, so a fast pass reads it by id while the list
        still misses it, and the book reads flat when the command answers: a delete
        deletes in one call."""
        manager = _make_manager(settings, tracking_store)
        sid = await seed_stopped_session(tracking_store, market=MarketType.STOCKS)
        await seed_bought(tracking_store, sid, "AAPL", "10", "100")
        venue = _Venue(manager, {"AAPL": "10"}, fills_after=1)

        with patch(self._SETTLE, 3.0), structlog.testing.capture_logs() as logs:
            run = manager.delete_session if delete else manager.liquidate_session
            result = await run(sid)

        assert result == LiquidationResult(closed=1, cancel_failed=[], close_failed={})
        assert _bookkeeping(logs) == [
            "reconciliation_pass",
            "fill_recorded",
            "reconciliation_pass",
        ]
        # Between the two full passes, one fast pass after the pause that lets the fill land.
        assert venue.broker.get_orders_since.await_count == 3
        if delete:
            assert await tracking_store.get_session(sid) is None
        else:
            [close] = venue.placed
            assert await self._close_fills(tracking_store, sid, [close.id]) == [close.id]
            assert await tracking_store.virtual_book.get_positions(sid) == []

    async def test_a_close_that_never_fills_answers_at_the_deadline(
        self, settings: Settings, tracking_store: TrackingStore, wait_clock: _WaitClock
    ) -> None:
        """A stock close outside regular hours waits for the open: liquidation answers
        when its wait runs out, the close shown working and the position left open."""
        manager = _make_manager(settings, tracking_store)
        sid = await seed_stopped_session(tracking_store, market=MarketType.STOCKS)
        await seed_bought(tracking_store, sid, "AAPL", "10", "100")
        _Venue(manager, {"AAPL": "10"})

        with patch(self._SETTLE, 1.5):
            result = await manager.liquidate_session(sid)

        assert result == LiquidationResult(
            closed=1,
            cancel_failed=[],
            close_failed={},
            left_open={"AAPL": Decimal("10")},
            left_working=["AAPL"],
        )
        assert wait_clock.now == pytest.approx(1.5, abs=0.001)
        [row] = await tracking_store.get_session_orders(sid, open_only=True)
        assert (row.symbol, row.side, row.status) == ("AAPL", "sell", "accepted")
        [held] = await tracking_store.virtual_book.get_positions(sid)
        assert (held.symbol, held.qty) == ("AAPL", Decimal("10"))

    async def test_positions_left_open_are_named_in_symbol_order(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        manager = _make_manager(settings, tracking_store)
        sid = await seed_stopped_session(tracking_store, market=MarketType.STOCKS)
        await seed_bought(tracking_store, sid, "MSFT", "5", "100")
        await seed_bought(tracking_store, sid, "AAPL", "10", "100")
        _Venue(manager, {"AAPL": "10", "MSFT": "5"})

        with patch(self._SETTLE, 0.3):
            result = await manager.liquidate_session(sid)

        assert result is not None
        assert list(result.left_open.items()) == [
            ("AAPL", Decimal("10")),
            ("MSFT", Decimal("5")),
        ]


_HELD_FOR_ORDERS = "insufficient qty available for order (requested: 10, available: 0)"
_TEN = {"AAPL": Decimal("10")}


@pytest.mark.usefixtures("wait_clock")
class TestAWorkingCloseIsLeftInPlace:
    """A liquidation or a delete leaves in place a market order the broker shows working
    that already closes a position whole, such as an earlier liquidation's close, and
    sends a close for every position nothing is closing (``_Venue``)."""

    _SETTLE = "printer.core.manager._SETTLE_SECONDS"

    async def _stocks(self, store: TrackingStore) -> str:
        """A stopped session holding AAPL 10."""
        sid = await seed_stopped_session(store, market=MarketType.STOCKS)
        await seed_bought(store, sid, "AAPL", "10", "100")
        return sid

    async def _pass(self, manager: StrategyManager, sid: str) -> None:
        """A background fast pass over *sid*."""
        await run_reconciliation(
            manager._store,
            manager._settings,
            structlog.get_logger(),
            brokers=manager._get_reconcile_brokers(),
            session_ids={sid},
            full=False,
        )

    async def test_after_hours_a_repeat_and_a_delete_send_nothing(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        """The first close waits for the open: the repeat and the delete leave it, and
        the delete refuses."""
        manager = _make_manager(settings, tracking_store)
        sid = await self._stocks(tracking_store)
        venue = _Venue(manager, {"AAPL": "10"})

        with patch(self._SETTLE, 0.3):
            first = await manager.liquidate_session(sid)
            again = await manager.liquidate_session(sid)
            deleted = await manager.delete_session(sid)

        assert first == LiquidationResult(
            closed=1, cancel_failed=[], close_failed={}, left_open=_TEN, left_working=["AAPL"]
        )
        assert (
            again
            == deleted
            == LiquidationResult(
                closed=0, cancel_failed=[], close_failed={}, left_open=_TEN, left_working=["AAPL"]
            )
        )
        assert (len(venue.placed), venue.cancels) == (1, [])
        assert venue.working() == [venue.placed[0].id]
        assert await tracking_store.get_session(sid) is not None

    async def test_a_close_ended_at_the_broker_unread_is_sent_again(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        """The first close was cancelled on the broker's site and its row not yet read:
        the pass before the closes reads it ended, so a new close goes out."""
        manager = _make_manager(settings, tracking_store)
        sid = await self._stocks(tracking_store)
        venue = _Venue(manager, {"AAPL": "10"})

        with patch(self._SETTLE, 0.3):
            await manager.liquidate_session(sid)
            [first] = venue.placed
            venue.end(first.id, OrderStatus.CANCELED)
            result = await manager.liquidate_session(sid)

        assert result == LiquidationResult(
            closed=1, cancel_failed=[], close_failed={}, left_open=_TEN, left_working=["AAPL"]
        )
        assert venue.cancels == []
        assert venue.working() == [venue.placed[1].id]

    @pytest.mark.parametrize("case", ["cancelled-on-site", "agent-cancelled", "retry"])
    async def test_a_close_with_its_cancel_pending_is_not_kept(
        self, settings: Settings, tracking_store: TrackingStore, case: str
    ) -> None:
        """A whole close whose cancel is pending is about to end: it isn't kept, and the
        close sent instead is refused while the pending cancel holds the shares. The
        operator cancelled the first close on the broker's site, its row not yet read;
        the agent cancelled its own market exit; or the retry follows a run that
        cancelled the first close."""
        manager = _make_manager(settings, tracking_store)
        sid = await self._stocks(tracking_store)
        venue = _Venue(manager, {"AAPL": "10"}, cancel_lag=3)

        with patch(self._SETTLE, 0.3):
            if case == "agent-cancelled":
                await venue.seed(
                    tracking_store, sid, "AAPL", OrderSide.SELL, "10", status="pending_cancel"
                )
            else:
                await manager.liquidate_session(sid)
                venue.request_cancel(venue.placed[0].id)
                if case == "retry":
                    await self._pass(manager, sid)
            result = await manager.liquidate_session(sid)

        assert result == LiquidationResult(
            closed=0, cancel_failed=[], close_failed={"AAPL": _HELD_FOR_ORDERS}
        )
        assert len(venue.placed) == 1
        assert venue.working() == []

    async def test_a_symbol_another_session_holds_is_sold_once(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        """Another session holds the symbol too, so a second close would pass the
        broker's check, and the first close fills during the repeat's wait: one close is
        placed, and the book ends flat."""
        manager = _make_manager(settings, tracking_store)
        sid = await self._stocks(tracking_store)
        other = await seed_stopped_session(tracking_store, market=MarketType.STOCKS)
        await seed_position(tracking_store, other, "AAPL", "10", "100", "0")
        venue = _Venue(manager, {"AAPL": "20"}, cancel_lag=3)

        with patch(self._SETTLE, 0.3):
            await manager.liquidate_session(sid)
            [close] = venue.placed
            # The repeat's pass before the closes still shows it working; the next fills it.
            venue.fill(close.id, after=2)
            venue.fills_after = 1
            result = await manager.liquidate_session(sid)

        assert result == LiquidationResult(closed=0, cancel_failed=[], close_failed={})
        assert len(venue.placed) == 1
        assert await tracking_store.virtual_book.get_positions(sid) == []
        [held] = await tracking_store.virtual_book.get_positions(other)
        assert held.qty == Decimal("10")

    @pytest.mark.parametrize("booked", [False, True], ids=["unbooked", "booked"])
    async def test_a_part_filled_close_is_left_working(
        self, settings: Settings, tracking_store: TrackingStore, booked: bool
    ) -> None:
        """The first close filled 4 of 10 and works on: it closes what is left, whether
        or not a pass has booked the 4."""
        manager = _make_manager(settings, tracking_store)
        sid = await self._stocks(tracking_store)
        venue = _Venue(manager, {"AAPL": "10"})

        with patch(self._SETTLE, 0.3):
            await manager.liquidate_session(sid)
            venue.fill(venue.placed[0].id, "4")
            if booked:
                await self._pass(manager, sid)
            result = await manager.liquidate_session(sid)

        assert result == LiquidationResult(
            closed=0,
            cancel_failed=[],
            close_failed={},
            left_open={"AAPL": Decimal("6")},
            left_working=["AAPL"],
        )
        assert (len(venue.placed), venue.cancels) == (1, [])

    @pytest.mark.parametrize(("qty", "closed"), [("10", 0), ("4", 1)], ids=["whole", "part"])
    async def test_an_agents_queued_market_exit(
        self, settings: Settings, tracking_store: TrackingStore, qty: str, closed: int
    ) -> None:
        """A first liquidation over the agent's queued market sale: one for the whole
        position already closes it and is left alone; one for part of it is cancelled,
        and a whole close goes out."""
        manager = _make_manager(settings, tracking_store)
        sid = await self._stocks(tracking_store)
        venue = _Venue(manager, {"AAPL": "10"})
        agent_exit = await venue.seed(tracking_store, sid, "AAPL", OrderSide.SELL, qty)

        with patch(self._SETTLE, 0.3):
            result = await manager.liquidate_session(sid)

        assert result == LiquidationResult(
            closed=closed, cancel_failed=[], close_failed={}, left_open=_TEN, left_working=["AAPL"]
        )
        assert venue.cancels == ([agent_exit] if closed else [])
        assert [o.qty for o in venue.placed[1:]] == [Decimal("10")] * closed

    async def test_a_failed_pass_keeps_nothing(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        """The first close ended at the broker unread, and both passes before the closes
        fail, so nothing shows whether it still works: it is cancelled with the rest, and
        a close goes out."""
        manager = _make_manager(settings, tracking_store)
        sid = await self._stocks(tracking_store)
        venue = _Venue(manager, {"AAPL": "10"})

        with patch(self._SETTLE, 0.3):
            await manager.liquidate_session(sid)
            [first] = venue.placed
            venue.end(first.id, OrderStatus.CANCELED)
            venue.outages = 2
            result = await manager.liquidate_session(sid)

        assert result == LiquidationResult(
            closed=1, cancel_failed=[], close_failed={}, left_open=_TEN, left_working=["AAPL"]
        )
        assert venue.cancels == [first.id]
        assert venue.working() == [venue.placed[1].id]

    # A failed pass drops the kept close, which may have filled before its cancel. The
    # broker's quantity check wouldn't stop a second close: another session holds the
    # symbol too.

    async def _stocks_held_twice(self, store: TrackingStore) -> str:
        """A stopped session holding AAPL 10, which another session holds too."""
        sid = await self._stocks(store)
        other = await seed_stopped_session(store, market=MarketType.STOCKS)
        await seed_position(store, other, "AAPL", "10", "100", "0")
        return sid

    # The agent's market sale of 4 is cancelled at once. Its sale of all 10 closes the
    # position, so it is kept until a failed pass drops it.

    @pytest.mark.parametrize(
        ("sale", "filled", "sent"),
        [
            ("4", "4", ["6"]),
            ("4", "1", ["9"]),
            ("4", None, ["10"]),
            ("10", "10", []),
            ("10", "4", ["6"]),
        ],
        ids=["sale-whole", "sale-part", "sale-unfilled", "close-whole", "close-part"],
    )
    async def test_an_order_filled_before_a_failed_pass_is_booked_first(
        self,
        settings: Settings,
        tracking_store: TrackingStore,
        sale: str,
        filled: str | None,
        sent: list[str],
    ) -> None:
        """The sale filled with no pass yet to book it, and both passes before the closes
        fail: the next pass, after a dropped close's cancel or in the wait, books the fill,
        and only what is left is sold."""
        manager = _make_manager(settings, tracking_store)
        sid = await self._stocks_held_twice(tracking_store)
        venue = _Venue(manager, {"AAPL": "20"}, fills_after=1)
        order = await venue.seed(tracking_store, sid, "AAPL", OrderSide.SELL, sale)
        if filled:
            venue.fill(order, filled)
        venue.outages = 2

        with patch(self._SETTLE, 0.3):
            result = await manager.liquidate_session(sid)

        assert result == LiquidationResult(closed=len(sent), cancel_failed=[], close_failed={})
        assert [o.qty for o in venue.placed[1:]] == [Decimal(qty) for qty in sent]
        assert await tracking_store.virtual_book.get_positions(sid) == []
        assert venue.holding("AAPL") == Decimal("10")

    @pytest.mark.parametrize(
        ("sale", "filled", "then_sent"),
        [
            ("4", "4", ["6"]),
            ("4", "1", ["9"]),
            ("4", None, ["10"]),
            ("10", "10", []),
            ("10", "4", ["6"]),
            ("10", None, ["10"]),
        ],
        ids=[
            "sale-whole",
            "sale-part",
            "sale-unfilled",
            "close-whole",
            "close-part",
            "close-unfilled",
        ],
    )
    async def test_a_position_unread_since_its_orders_cancel_gets_no_close(
        self,
        settings: Settings,
        tracking_store: TrackingStore,
        sale: str,
        filled: str | None,
        then_sent: list[str],
    ) -> None:
        """The same sale, and every pass fails: the book may still show shares already
        sold, so no close goes out for them, and the position is named. MSFT, none of whose
        orders was cancelled, is closed. The next liquidation sells exactly what is left."""
        manager = _make_manager(settings, tracking_store)
        sid = await self._stocks_held_twice(tracking_store)
        await seed_bought(tracking_store, sid, "MSFT", "5", "100")
        venue = _Venue(manager, {"AAPL": "20", "MSFT": "5"})
        order = await venue.seed(tracking_store, sid, "AAPL", OrderSide.SELL, sale)
        if filled:
            venue.fill(order, filled)
        venue.outages = 100

        with patch(self._SETTLE, 0.3):
            blind = await manager.liquidate_session(sid)
            assert [(o.symbol, o.qty) for o in venue.placed[1:]] == [("MSFT", Decimal("5"))]
            venue.fill(venue.placed[1].id)
            venue.outages, venue.fills_after = 0, 1
            result = await manager.liquidate_session(sid)

        assert blind == LiquidationResult(
            closed=1,
            cancel_failed=[],
            close_failed={},
            left_open=_TEN | {"MSFT": Decimal("5")},
            left_working=["MSFT"],
            left_unread=["AAPL"],
        )
        assert result == LiquidationResult(closed=len(then_sent), cancel_failed=[], close_failed={})
        assert [o.qty for o in venue.placed[2:]] == [Decimal(qty) for qty in then_sent]
        assert await tracking_store.virtual_book.get_positions(sid) == []
        assert venue.holding("AAPL") == Decimal("10")

    @pytest.mark.parametrize(("filled", "left"), [("10", []), ("4", ["6"])], ids=["whole", "part"])
    @pytest.mark.parametrize("fails", [1, 100], ids=["one-read-fails", "every-read-fails"])
    async def test_a_pass_that_skips_the_cancelled_order_is_no_read_of_it(
        self,
        settings: Settings,
        tracking_store: TrackingStore,
        filled: str,
        left: list[str],
        fails: int,
    ) -> None:
        """A stop too old for the broker's order list has just filled, whole or in part.
        The list reads, but the stop's own read by id fails, so the pass skips it and
        still runs: no close goes out until a pass reads the stop, in the wait or in the
        next liquidation, and then only for what it left."""
        manager = _make_manager(settings, tracking_store)
        sid = await self._stocks_held_twice(tracking_store)
        venue = _Venue(manager, {"AAPL": "20"}, fills_after=1)
        stop = await venue.seed(
            tracking_store, sid, "AAPL", OrderSide.SELL, "10", order_type=OrderType.STOP
        )
        venue.fill(stop, filled)
        venue.unlisted[stop] = fails

        with patch(self._SETTLE, 0.3):
            result = await manager.liquidate_session(sid)
            if fails > 1:
                assert result == LiquidationResult(
                    closed=0,
                    cancel_failed=[],
                    close_failed={},
                    left_open=_TEN,
                    left_unread=["AAPL"],
                )
                assert len(venue.placed) == 1
                venue.unlisted[stop] = 0
                result = await manager.liquidate_session(sid)

        assert result == LiquidationResult(closed=len(left), cancel_failed=[], close_failed={})
        assert [o.qty for o in venue.placed[1:]] == [Decimal(qty) for qty in left]
        assert await tracking_store.virtual_book.get_positions(sid) == []
        assert venue.holding("AAPL") == Decimal("10")

    @pytest.mark.parametrize("filled", [True, False], ids=["filled", "unfilled"])
    async def test_a_cancelled_buy_that_may_have_filled_is_named(
        self, settings: Settings, tracking_store: TrackingStore, filled: bool
    ) -> None:
        """The agent's resting buy opens a position the book doesn't have. It is cancelled
        while no pass can read the broker, so it may have filled: the run names it. The
        next, once reads are back, closes what it bought or finds nothing to close."""
        manager = _make_manager(settings, tracking_store)
        sid = await seed_stopped_session(tracking_store, market=MarketType.STOCKS)
        venue = _Venue(manager, {"AAPL": "0"}, fills_after=1)
        buy = await venue.seed(
            tracking_store, sid, "AAPL", OrderSide.BUY, "5", order_type=OrderType.LIMIT
        )
        if filled:
            venue.fill(buy)
        venue.outages = 100

        with patch(self._SETTLE, 0.3):
            blind = await manager.liquidate_session(sid)
            venue.outages = 0
            result = await manager.liquidate_session(sid)

        assert blind == LiquidationResult(
            closed=0, cancel_failed=[], close_failed={}, maybe_opened=["AAPL"]
        )
        assert result == LiquidationResult(closed=int(filled), cancel_failed=[], close_failed={})
        assert venue.holding("AAPL") == ZERO

    async def test_only_the_cancelled_buy_left_unread_is_named(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        """Two resting buys are cancelled. One reads back cancelled, with nothing filled,
        and the other can't be read for the whole run: only that one may have filled."""
        manager = _make_manager(settings, tracking_store)
        sid = await seed_stopped_session(tracking_store, market=MarketType.STOCKS)
        venue = _Venue(manager, {"AAPL": "0", "MSFT": "0"})
        for symbol in ("AAPL", "MSFT"):
            buy = await venue.seed(
                tracking_store, sid, symbol, OrderSide.BUY, "5", order_type=OrderType.LIMIT
            )
        venue.unlisted[buy] = 100

        with patch(self._SETTLE, 0.3):
            result = await manager.liquidate_session(sid)

        assert result == LiquidationResult(
            closed=0, cancel_failed=[], close_failed={}, maybe_opened=["MSFT"]
        )
        assert result.unclosed
        assert len(venue.cancels) == 2

    async def test_an_unread_order_leaves_another_positions_close_in_place(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        """The agent's stop on AAPL can never be read. MSFT's own market close is read
        working beside it: it stays, neither cancelled nor sent again."""
        manager = _make_manager(settings, tracking_store)
        sid = await self._stocks(tracking_store)
        await seed_bought(tracking_store, sid, "MSFT", "5", "100")
        venue = _Venue(manager, {"AAPL": "10", "MSFT": "5"})
        stop = await venue.seed(
            tracking_store, sid, "AAPL", OrderSide.SELL, "10", order_type=OrderType.STOP
        )
        await venue.seed(tracking_store, sid, "MSFT", OrderSide.SELL, "5")
        venue.unlisted[stop] = 100

        with patch(self._SETTLE, 0.3):
            result = await manager.liquidate_session(sid)

        assert result == LiquidationResult(
            closed=0,
            cancel_failed=[],
            close_failed={},
            left_open=_TEN | {"MSFT": Decimal("5")},
            left_working=["MSFT"],
            left_unread=["AAPL"],
        )
        assert (len(venue.placed), venue.cancels) == (2, [stop])

    async def test_a_fill_reported_with_no_price_holds_the_close(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        """The agent's sale of 4 filled and the broker reports it with no price yet, so the
        book can't take the fill: no close goes out for a quantity known to be wrong."""
        manager = _make_manager(settings, tracking_store)
        sid = await self._stocks_held_twice(tracking_store)
        venue = _Venue(manager, {"AAPL": "20"}, fills_after=1)
        venue.fill(await venue.seed(tracking_store, sid, "AAPL", OrderSide.SELL, "4"))
        venue.unpriced = True

        with patch(self._SETTLE, 0.3):
            unpriced = await manager.liquidate_session(sid)
            assert len(venue.placed) == 1
            venue.unpriced = False
            result = await manager.liquidate_session(sid)

        assert unpriced == LiquidationResult(
            closed=0, cancel_failed=[], close_failed={}, left_open=_TEN, left_unread=["AAPL"]
        )
        assert result == LiquidationResult(closed=1, cancel_failed=[], close_failed={})
        assert venue.holding("AAPL") == Decimal("10")

    async def test_an_unread_leg_holds_the_close_of_the_leg_that_covers_it(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        """The agent's order for a second spread filled as it was cancelled. A pass reads
        its long leg and not its short one, so the book shows no short beside the long:
        the long isn't sold, since it covers a short the book doesn't have yet."""
        manager = _make_manager(settings, tracking_store)
        long, short = _occ("P", 55, expiry="351221"), _occ("P", 54, expiry="351221")
        sid = await seed_stopped_session(
            tracking_store, positions={long: "1"}, market=MarketType.OPTIONS
        )
        venue = _Venue(manager, {long: "1", short: "1"})
        for symbol, side, fails in ((long, OrderSide.BUY, 0), (short, OrderSide.SELL, 100)):
            leg = await venue.seed(
                tracking_store, sid, symbol, side, "1", order_type=OrderType.LIMIT
            )
            venue.fill(leg)
            venue.unlisted[leg] = fails

        with patch(self._SETTLE, 0.3):
            result = await manager.liquidate_session(sid)

        assert result == LiquidationResult(
            closed=0,
            cancel_failed=[],
            close_failed={},
            left_open={long: Decimal("2")},
            left_unread=[long],
            maybe_opened=[short],
        )
        assert len(venue.placed) == 2

    # The broker took a close whose answer was lost, so the book has no order for it.

    @pytest.mark.parametrize("filled", ["10", "4", None], ids=["whole", "part", "working"])
    async def test_a_close_whose_answer_was_lost_is_not_sent_again(
        self, settings: Settings, tracking_store: TrackingStore, filled: str | None
    ) -> None:
        """No pass of that run can read the broker either. The next run's first pass adopts
        the close, though another position's close is still working and the other broker
        can't be read: a fill is booked, and a close still working is left in place."""
        manager = _make_manager(settings, tracking_store)
        sid = await self._stocks_held_twice(tracking_store)
        await seed_bought(tracking_store, sid, "MSFT", "5", "100")
        venue = _Venue(manager, {"AAPL": "20", "MSFT": "5"}, lag=False)
        venue.answers_lost, venue.outages = frozenset({"AAPL"}), 100
        kalshi = cast(AsyncMock, manager._get_reconcile_brokers()[BrokerName.KALSHI])
        kalshi.get_positions = AsyncMock(side_effect=KalshiAPIError(503, "unavailable"))

        with patch(self._SETTLE, 0.3):
            first = await manager.liquidate_session(sid)
            [lost] = [o.id for o in venue.placed if o.symbol == "AAPL"]
            if filled:
                venue.fill(lost, filled)
            venue.outages = 0
            again = await manager.liquidate_session(sid)

        msft = {"MSFT": Decimal("5")}
        assert first == LiquidationResult(
            closed=1,
            cancel_failed=[],
            close_failed={"AAPL": None},
            left_open=msft,
            left_working=["MSFT"],
        )
        left = {} if filled == "10" else {"AAPL": Decimal("10") - Decimal(filled or 0)}
        assert again == LiquidationResult(
            closed=0,
            cancel_failed=[],
            close_failed={},
            left_open=left | msft,
            left_working=[*left, "MSFT"],
        )
        assert (len(venue.placed), venue.cancels) == (2, [])
        kalshi.get_positions.assert_not_awaited()

    @pytest.mark.parametrize(
        ("market", "symbol", "qty"),
        [
            (MarketType.CRYPTO, "BTC/USD", "0.5"),
            (MarketType.OPTIONS, _occ("P", 55, expiry="351221"), "2"),
            (MarketType.PREDICTION, "KXEXAMPLE-27JAN01-T1:yes", "2"),
        ],
        ids=["crypto", "option", "contract"],
    )
    async def test_a_lost_close_that_went_through_is_booked_by_a_full_pass(
        self,
        settings: Settings,
        tracking_store: TrackingStore,
        market: MarketType,
        symbol: str,
        qty: str,
    ) -> None:
        """As the answer tells the operator: whatever the market, the background full pass
        books the close once it can read the broker, with nothing to record by hand."""
        manager = _make_manager(settings, tracking_store)
        sid = await seed_stopped_session(tracking_store, market=market)
        await seed_bought(tracking_store, sid, symbol, qty, "0.30")
        venue: _Venue | _Kalshi
        if market is MarketType.PREDICTION:
            venue = _Kalshi(manager, {symbol: qty}, lag=False)
        else:
            venue = _Venue(manager, {symbol: qty}, fills_after=0, lag=False)
        send = venue.broker.close_position.side_effect

        async def lose_the_answer(*args: Any, **kwargs: Any) -> BrokerOrderInfo:
            await send(*args, **kwargs)
            raise httpx.ReadTimeout("")

        venue.broker.close_position = AsyncMock(side_effect=lose_the_answer)
        with patch("printer.core.reconciliation.run_reconciliation", side_effect=RuntimeError):
            result = await manager.liquidate_session(sid)
        assert result is not None and result.close_failed == {symbol: None}

        await run_reconciliation(
            tracking_store,
            settings,
            structlog.get_logger(),
            brokers=manager._get_reconcile_brokers(),
        )

        assert await tracking_store.virtual_book.get_positions(sid) == []
        assert await verify_session_ledger(tracking_store, sid) == []

    async def test_a_lost_answer_the_last_pass_settles_is_not_in_doubt(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        """The same loss, and the run's last pass adopts the close, still working: the
        position has a closing order, like any other."""
        manager = _make_manager(settings, tracking_store)
        sid = await self._stocks(tracking_store)
        venue = _Venue(manager, {"AAPL": "10"}, lag=False)
        venue.answers_lost = frozenset({"AAPL"})

        result = await manager.liquidate_session(sid)

        assert result == LiquidationResult(
            closed=1, cancel_failed=[], close_failed={}, left_open=_TEN, left_working=["AAPL"]
        )

    async def test_a_close_refused_for_a_lost_one_still_working_is_no_failure(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        """The next run is so soon that the broker's order list still misses the lost
        close: a second one goes out, and is refused while the first holds the shares. The
        last pass adopts the first, so the position has a closing order."""
        manager = _make_manager(settings, tracking_store)
        sid = await self._stocks(tracking_store)
        venue = _Venue(manager, {"AAPL": "10"})
        venue.answers_lost, venue.outages = frozenset({"AAPL"}), 100
        await manager.liquidate_session(sid)
        venue.answers_lost, venue.outages = frozenset(), 0

        result = await manager.liquidate_session(sid)

        assert result == LiquidationResult(
            closed=1, cancel_failed=[], close_failed={}, left_open=_TEN, left_working=["AAPL"]
        )
        assert len(venue.placed) == 1

    async def test_a_first_pass_that_fails_after_reading_the_orders_changes_nothing(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        """A full pass also reads the account's income records, here refused, which fails it
        after it has read every order. The agent's filled sale is ended in the book, so
        what is left is closed at once, and the repeat leaves that close in place."""
        manager = _make_manager(settings, tracking_store)
        sid = await self._stocks(tracking_store)
        venue = _Venue(manager, {"AAPL": "10"})
        sale = await venue.seed(tracking_store, sid, "AAPL", OrderSide.SELL, "4")
        venue.fill(sale)
        venue.broker.get_income_activities = AsyncMock(
            side_effect=AlpacaAPIError(500, "internal error")
        )

        with patch(self._SETTLE, 0.3):
            first = await manager.liquidate_session(sid)
            again = await manager.liquidate_session(sid)

        six = {"AAPL": Decimal("6")}
        assert first == LiquidationResult(
            closed=1, cancel_failed=[], close_failed={}, left_open=six, left_working=["AAPL"]
        )
        assert again == LiquidationResult(
            closed=0, cancel_failed=[], close_failed={}, left_open=six, left_working=["AAPL"]
        )
        assert [o.qty for o in venue.placed] == [Decimal("4"), Decimal("6")]
        assert venue.cancels == [sale]

    async def test_a_first_pass_that_hangs_does_not_hold_up_the_closes(
        self, settings: Settings, tracking_store: TrackingStore, wait_clock: _WaitClock
    ) -> None:
        """Every read hangs until a close is sent. With no order open, nothing but the first
        pass reads the broker before the closes, and it is given up on."""
        manager = _make_manager(settings, tracking_store)
        sid = await self._stocks(tracking_store)
        venue = _Venue(manager, {"AAPL": "10"}, fills_after=1)
        read = venue.broker.get_orders_since.side_effect

        async def hang_until_a_close(*args: object, **kwargs: object) -> list[Order]:
            if not venue.placed:
                await wait_clock.hang()
            orders: list[Order] = read(*args, **kwargs)
            return orders

        venue.broker.get_orders_since = AsyncMock(side_effect=hang_until_a_close)

        with patch(self._SETTLE, 0.3):
            result = await manager.liquidate_session(sid)

        assert result == LiquidationResult(closed=1, cancel_failed=[], close_failed={})
        assert wait_clock.now == pytest.approx(10.3, abs=0.001)
        assert await tracking_store.virtual_book.get_positions(sid) == []

    async def test_a_kept_close_that_ends_in_the_wait_is_not_marked_working(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        """The first close is kept at the pass before the closes and expires during the
        repeat's wait: the repeat sends nothing and names the position held with no close
        working, and the next liquidation sends one."""
        manager = _make_manager(settings, tracking_store)
        sid = await self._stocks(tracking_store)
        venue = _Venue(manager, {"AAPL": "10"})

        with patch(self._SETTLE, 0.3):
            await manager.liquidate_session(sid)
            [first] = venue.placed
            # The repeat's pass before the closes still shows it working; the next, ended.
            venue.end(first.id, OrderStatus.EXPIRED, after=2)
            again = await manager.liquidate_session(sid)
            assert venue.working() == []
            then = await manager.liquidate_session(sid)

        assert again == LiquidationResult(
            closed=0, cancel_failed=[], close_failed={}, left_open=_TEN
        )
        assert then == LiquidationResult(
            closed=1, cancel_failed=[], close_failed={}, left_open=_TEN, left_working=["AAPL"]
        )
        assert venue.working() == [venue.placed[1].id]

    # The pass before the closes can change what a kept close closes: what it shows no
    # longer closing a position whole is cancelled, and the position gets a close.

    async def test_a_long_options_sale_is_cancelled_before_a_short_can_appear(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        """The agent's market sale of a long put works beside its sale to open a put on
        the long's side, and the opening sale fills before its cancel lands: the pass
        books a short the long covers. The long's sale was cancelled with the rest,
        before the pass, and the long waits for the short's buy-back."""
        manager = _make_manager(settings, tracking_store)
        long, short = _occ("P", 55, expiry="351221"), _occ("P", 54, expiry="351221")
        sid = await seed_stopped_session(
            tracking_store, positions={long: "1"}, market=MarketType.OPTIONS
        )
        venue = _Venue(manager, {long: "1"}, cancel_lag=2)
        sale = await venue.seed(tracking_store, sid, long, OrderSide.SELL, "1")
        opening = await venue.seed(tracking_store, sid, short, OrderSide.SELL, "1")
        venue.fill(opening, after=1)
        # The long's sale fills unless its cancel lands first.
        venue.fill(sale, after=3)

        with patch(self._SETTLE, 0.3):
            result = await manager.liquidate_session(sid)

        assert result == LiquidationResult(
            closed=1,
            cancel_failed=[],
            close_failed={},
            held=[long],
            left_open={short: Decimal("-1")},
            left_working=[short],
        )
        assert sorted(venue.cancels) == sorted([sale, opening])
        book = {p.symbol: p.qty for p in await tracking_store.virtual_book.get_positions(sid)}
        assert book == {long: Decimal("1"), short: Decimal("-1")}

    async def test_closes_that_no_longer_add_up_are_replaced_by_a_whole_close(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        """Two market sales, of 6 and 4, close the position together; the 4 was
        cancelled on the broker's site and its row not yet read. The 6 alone no longer
        closes it, so it is cancelled and read again, and a whole close goes out, with no
        wait for either."""
        manager = _make_manager(settings, tracking_store)
        sid = await self._stocks(tracking_store)
        venue = _Venue(manager, {"AAPL": "10"})
        six = await venue.seed(tracking_store, sid, "AAPL", OrderSide.SELL, "6")
        four = await venue.seed(tracking_store, sid, "AAPL", OrderSide.SELL, "4")
        venue.end(four, OrderStatus.CANCELED)

        with patch(self._SETTLE, 0):
            result = await manager.liquidate_session(sid)

        assert result == LiquidationResult(
            closed=1, cancel_failed=[], close_failed={}, left_open=_TEN, left_working=["AAPL"]
        )
        assert venue.cancels == [six]
        assert [o.qty for o in venue.placed if o.id in venue.working()] == [Decimal("10")]

    async def test_a_kept_close_whose_position_grows_in_the_pass_is_replaced(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        """The agent's market sale closes AAPL 10, and its market buy of 5 filled before
        its cancel arrived: the pass books 15, so the sale is cancelled and a close for
        15 goes out."""
        manager = _make_manager(settings, tracking_store)
        sid = await self._stocks(tracking_store)
        venue = _Venue(manager, {"AAPL": "10"})
        sale = await venue.seed(tracking_store, sid, "AAPL", OrderSide.SELL, "10")
        buy = await venue.seed(tracking_store, sid, "AAPL", OrderSide.BUY, "5")
        venue.fill(buy)

        with patch(self._SETTLE, 0.3):
            result = await manager.liquidate_session(sid)

        assert result == LiquidationResult(
            closed=1,
            cancel_failed=[],
            close_failed={},
            left_open={"AAPL": Decimal("15")},
            left_working=["AAPL"],
        )
        assert venue.cancels == [buy, sale]
        assert [o.qty for o in venue.placed if o.id in venue.working()] == [Decimal("15")]

    async def test_a_dropped_close_whose_cancel_fails_closes_nothing(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        manager = _make_manager(settings, tracking_store)
        sid = await self._stocks(tracking_store)
        venue = _Venue(manager, {"AAPL": "10"})
        six = await venue.seed(tracking_store, sid, "AAPL", OrderSide.SELL, "6")
        venue.end(
            await venue.seed(tracking_store, sid, "AAPL", OrderSide.SELL, "4"), OrderStatus.CANCELED
        )
        venue.broker.cancel_order = AsyncMock(side_effect=AlpacaAPIError(500, "internal error"))

        result = await manager.liquidate_session(sid)

        assert result == LiquidationResult(closed=0, cancel_failed=["AAPL"], close_failed={})
        venue.broker.cancel_order.assert_awaited_once_with(six, symbol="AAPL")
        assert len(venue.placed) == 2

    @pytest.mark.parametrize(
        ("qty", "account", "side"),
        [("10", "20", OrderSide.SELL), ("-10", "-10", OrderSide.BUY)],
        ids=["long-another-session-holds", "short"],
    )
    async def test_a_dropped_close_that_fills_before_its_cancel_ends_is_booked_first(
        self,
        settings: Settings,
        tracking_store: TrackingStore,
        qty: str,
        account: str,
        side: OrderSide,
    ) -> None:
        """Two market closes, of 6 and 4; the 4 was cancelled on the broker's site,
        unread, so the 6 is cancelled too. The broker takes a read of its order list to
        end a cancel, and the 6 fills first: a pass books it before the whole close is
        sized, so the position is closed once. The broker's quantity check wouldn't stop
        a second close: another session holds the long's shares too, and a buy isn't
        checked."""
        manager = _make_manager(settings, tracking_store)
        sid = await seed_stopped_session(tracking_store, market=MarketType.STOCKS)
        await seed_position(tracking_store, sid, "AAPL", qty, "100", "0")
        if side is OrderSide.SELL:
            other = await seed_stopped_session(tracking_store, market=MarketType.STOCKS)
            await seed_position(tracking_store, other, "AAPL", "10", "100", "0")
        venue = _Venue(manager, {"AAPL": account}, cancel_lag=1, fills_after=1)
        six = await venue.seed(tracking_store, sid, "AAPL", side, "6")
        venue.end(await venue.seed(tracking_store, sid, "AAPL", side, "4"), OrderStatus.CANCELED)
        venue.fill(six, after=2)

        with patch(self._SETTLE, 0.3):
            result = await manager.liquidate_session(sid)

        assert result == LiquidationResult(closed=1, cancel_failed=[], close_failed={})
        assert await tracking_store.virtual_book.get_positions(sid) == []
        assert venue.holding("AAPL") == Decimal(account) - Decimal(qty)


@pytest.mark.usefixtures("wait_clock")
class TestAnOrderTheBookNeverRecorded:
    """The broker took an order of a session holding nothing, and the book never got its
    row: the answer, or the save, was lost. A liquidation and a delete start with a full
    pass whatever the book holds, so what is left of the order is cancelled and what it
    bought is closed."""

    _SETTLE = "printer.core.manager._SETTLE_SECONDS"

    async def _assert_flat(self, store: TrackingStore, sid: str, *, deleted: bool) -> None:
        if deleted:
            assert await store.get_session(sid) is None
            return
        assert await store.virtual_book.get_positions(sid) == []
        assert await store.get_session_orders(sid, open_only=True) == []
        assert await verify_session_ledger(store, sid) == []

    @pytest.mark.parametrize("delete", [False, True], ids=["liquidate", "delete"])
    @pytest.mark.parametrize("filled", [None, "1", "3"], ids=["resting", "part", "whole"])
    @pytest.mark.parametrize(
        ("market", "symbol"),
        [
            (MarketType.STOCKS, "AAPL"),
            (MarketType.CRYPTO, "BTC/USD"),
            (MarketType.OPTIONS, _occ("P", 55, expiry="351221")),
        ],
        ids=["stock", "crypto", "option"],
    )
    async def test_it_is_cancelled_and_its_position_closed(
        self,
        settings: Settings,
        tracking_store: TrackingStore,
        market: MarketType,
        symbol: str,
        filled: str | None,
        delete: bool,
    ) -> None:
        """The cancel still reads pending after the pass that follows it, and the answer
        waits for it to end."""
        manager = _make_manager(settings, tracking_store)
        sid = await seed_stopped_session(tracking_store, market=market)
        venue = _Venue(manager, {symbol: "0"}, cancel_lag=2, fills_after=0, lag=False)
        buy = await venue.seed(
            tracking_store,
            sid,
            symbol,
            OrderSide.BUY,
            "3",
            order_type=OrderType.LIMIT,
            recorded=False,
        )
        if filled:
            venue.fill(buy, filled)

        run = manager.delete_session if delete else manager.liquidate_session
        with patch(self._SETTLE, 0.3):
            result = await run(sid)

        closes = [Decimal(filled)] if filled else []
        assert result == LiquidationResult(closed=len(closes), cancel_failed=[], close_failed={})
        assert venue.cancels == ([] if filled == "3" else [buy])
        assert [o.qty for o in venue.placed[1:]] == closes
        assert (venue.working(), venue.holding(symbol)) == ([], ZERO)
        await self._assert_flat(tracking_store, sid, deleted=delete)

    @pytest.mark.parametrize("delete", [False, True], ids=["liquidate", "delete"])
    @pytest.mark.parametrize("filled", ["0", "1", "3"], ids=["resting", "part", "whole"])
    async def test_a_contract_order_is_too(
        self, settings: Settings, tracking_store: TrackingStore, filled: str, delete: bool
    ) -> None:
        manager = _make_manager(settings, tracking_store)
        sid = await seed_stopped_session(tracking_store, market=MarketType.PREDICTION)
        symbol, bought = "KXEXAMPLE-27JAN01-T1:yes", Decimal(filled)
        exchange = _Kalshi(manager, {symbol: filled}, lag=False)
        exchange.placed.append(
            ContractOrder(
                order_id="lost",
                client_order_id=f"ptr-{sid[:8]}-lost",
                ticker="KXEXAMPLE-27JAN01-T1",
                outcome_side=ContractSide.YES,
                status=ContractOrderStatus.EXECUTED if bought == 3 else ContractOrderStatus.RESTING,
                count=Decimal("3"),
                filled_count=bought,
                taker_fill_cost=bought * Decimal("0.30"),
            )
        )
        exchange.broker.cancel_order = AsyncMock(return_value=3 - bought)

        run = manager.delete_session if delete else manager.liquidate_session
        result = await run(sid)

        closes = [bought] if bought else []
        assert result == LiquidationResult(closed=len(closes), cancel_failed=[], close_failed={})
        assert exchange.broker.cancel_order.await_count == int(bought < 3)
        assert [o.filled_count for o in exchange.placed[1:]] == closes
        assert exchange.holdings[symbol] == ZERO
        await self._assert_flat(tracking_store, sid, deleted=delete)

    async def _bought(
        self,
        manager: StrategyManager,
        store: TrackingStore,
        account: str,
        *,
        recorded: bool = False,
    ) -> tuple[_Venue, str]:
        """A session whose buy of 3 AAPL filled, not in its book unless *recorded*, in an
        account now holding *account* AAPL, 10 of them another session's."""
        other = await seed_stopped_session(store, market=MarketType.STOCKS)
        await seed_bought(store, other, "AAPL", "10", "100")
        sid = await seed_stopped_session(store, market=MarketType.STOCKS)
        venue = _Venue(manager, {}, fills_after=0, lag=False)
        venue.fill(await venue.seed(store, sid, "AAPL", OrderSide.BUY, "3", recorded=recorded))
        venue.shares["AAPL"] = Decimal(account) - 3
        return venue, sid

    @pytest.mark.parametrize("delete", [False, True], ids=["liquidate", "delete"])
    @pytest.mark.parametrize(
        ("account", "reads"),
        [("10", "fine"), ("12", "fine"), ("10", "no-positions")],
        ids=["all-sold", "part-sold", "all-sold-unseen"],
    )
    async def test_what_was_sold_at_the_broker_since_is_not_sold_again(
        self,
        settings: Settings,
        tracking_store: TrackingStore,
        account: str,
        reads: str,
        delete: bool,
    ) -> None:
        """No book held the shares, so their sale couldn't be recorded. Once found they can
        be, and the delete then sells only the rest."""
        manager = _make_manager(settings, tracking_store)
        venue, sid = await self._bought(manager, tracking_store, account)
        positions = venue.broker.get_positions.side_effect
        if reads == "no-positions":
            venue.broker.get_positions.side_effect = AlpacaAPIError(503, "service unavailable")

        run = manager.delete_session if delete else manager.liquidate_session
        result = await run(sid)

        assert result == LiquidationResult(
            closed=0,
            cancel_failed=[],
            close_failed={},
            left_open={"AAPL": Decimal("3")},
            left_unconfirmed=["AAPL"],
        )
        assert venue.holding("AAPL") == Decimal(account)

        venue.broker.get_positions.side_effect = positions
        sold = 13 - Decimal(account)
        await manager.record_external_close(sid, "AAPL", Decimal("100"), qty=sold)
        assert await manager.delete_session(sid) is not None
        assert await tracking_store.get_session(sid) is None
        assert [o.qty for o in venue.placed[1:]] == ([3 - sold] if sold < 3 else [])
        assert venue.holding("AAPL") == Decimal("10")

    async def test_a_pass_that_saw_no_account_confirms_nothing_it_found(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        """The 3 bought of 5 were sold at the broker. The first pass finds the order and fails to
        read the positions; the next, which reads only orders, succeeds and says nothing of them."""
        manager = _make_manager(settings, tracking_store)
        sid = await seed_stopped_session(tracking_store, market=MarketType.STOCKS)
        venue = _Venue(manager, {"AAPL": "-3"}, fills_after=0, lag=False)
        buy = await venue.seed(
            tracking_store,
            sid,
            "AAPL",
            OrderSide.BUY,
            "5",
            order_type=OrderType.LIMIT,
            recorded=False,
        )
        venue.fill(buy, "3")
        venue.broker.get_positions.side_effect = AlpacaAPIError(503, "service unavailable")

        result = await manager.liquidate_session(sid)

        assert result is not None and result.left_unconfirmed == ["AAPL"]
        assert (venue.cancels, venue.placed[1:], venue.holding("AAPL")) == ([buy], [], ZERO)

    @pytest.mark.parametrize("bought_back", [True, False])
    async def test_a_short_it_finds_is_bought_back_once(
        self, settings: Settings, tracking_store: TrackingStore, bought_back: bool
    ) -> None:
        """A lost sale of 3 left the account short, unless they were bought back there since."""
        manager = _make_manager(settings, tracking_store)
        sid = await seed_stopped_session(tracking_store, market=MarketType.STOCKS)
        venue = _Venue(manager, {"AAPL": "3" if bought_back else "0"}, fills_after=0, lag=False)
        venue.fill(
            await venue.seed(tracking_store, sid, "AAPL", OrderSide.SELL, "3", recorded=False)
        )

        result = await manager.liquidate_session(sid)

        assert result is not None and result.unclosed is bought_back
        assert result.left_unconfirmed == (["AAPL"] if bought_back else [])
        assert [(o.side, o.qty) for o in venue.placed[1:]] == (
            [] if bought_back else [(OrderSide.BUY, Decimal("3"))]
        )
        assert venue.holding("AAPL") == ZERO

    @pytest.mark.parametrize("account", ["13", "15"], ids=["held", "held-and-more"])
    async def test_it_is_closed_beside_what_else_the_account_holds(
        self, settings: Settings, tracking_store: TrackingStore, account: str
    ) -> None:
        manager = _make_manager(settings, tracking_store)
        venue, sid = await self._bought(manager, tracking_store, account)

        result = await manager.liquidate_session(sid)

        assert result == LiquidationResult(closed=1, cancel_failed=[], close_failed={})
        assert venue.holding("AAPL") == Decimal(account) - 3

    @pytest.mark.parametrize("held", ["position", "order"])
    async def test_a_book_that_held_something_closes_what_it_holds(
        self, settings: Settings, tracking_store: TrackingStore, held: str
    ) -> None:
        """A position it held, or one its own recorded order opened, is closed whatever the
        account was seen to hold."""
        manager = _make_manager(settings, tracking_store)
        venue, sid = await self._bought(manager, tracking_store, "10", recorded=True)
        if held == "position":
            await run_reconciliation(
                tracking_store,
                settings,
                structlog.get_logger(),
                brokers=manager._get_reconcile_brokers(),
                full=False,
            )

        result = await manager.liquidate_session(sid)

        assert result == LiquidationResult(closed=1, cancel_failed=[], close_failed={})
        assert [o.qty for o in venue.placed[1:]] == [Decimal("3")]


class TestListActive:
    async def test_list_active_empty(self, settings: Settings, tracking_store: TrackingStore):
        manager = _make_manager(settings, tracking_store)
        assert manager.list_active() == []

    async def test_reaps_done_tasks(self, settings: Settings, tracking_store: TrackingStore):
        manager = _make_manager(settings, tracking_store)

        with patch("printer.core.manager.run_strategy_loop", new_callable=AsyncMock):
            await manager.start_strategy("noop")
            # AsyncMock returns immediately so the task completes
            await asyncio.sleep(0.05)

        # Task is done, should be reaped
        active = manager.list_active()
        assert len(active) == 0


class TestOpsSchedule:
    """`_next_ops_wait` — the ops review scheduler clock."""

    _INTERVAL = 12 * 3600.0

    async def _seed(
        self, store: TrackingStore, run_id: str, *, ago: float, status: AgentRunStatus
    ) -> None:
        await seed_ops_attempt(store, run_id, ago=timedelta(seconds=ago), status=status)

    async def _wait(self, settings: Settings, store: TrackingStore) -> float:
        manager = _make_manager(settings, store)
        return await manager._next_ops_wait(self._INTERVAL, Mock(), "test")

    async def test_no_history_waits_full_interval(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        assert await self._wait(settings, tracking_store) == self._INTERVAL

    async def test_recent_completion_waits_out_the_remainder(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        await self._seed(tracking_store, "c1", ago=3600, status=AgentRunStatus.COMPLETED)
        assert await self._wait(settings, tracking_store) == pytest.approx(
            self._INTERVAL - 3600, abs=5
        )

    async def test_overdue_completion_does_not_fire_immediately(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        """A long outage leaves the clock overdue — boot must not fire instantly."""
        await self._seed(tracking_store, "c1", ago=30 * 3600, status=AgentRunStatus.COMPLETED)
        assert await self._wait(settings, tracking_store) == OPS_MIN_WAIT

    @pytest.mark.parametrize(
        ("kills", "due"),
        [
            (1, OPS_RETRY_BACKOFF),
            (2, OPS_RETRY_BACKOFF * 2),
            (4, OPS_RETRY_BACKOFF * 8),
            (8, _INTERVAL),  # saturated at the interval
        ],
    )
    async def test_aborted_runs_retry_and_back_off(
        self,
        settings: Settings,
        tracking_store: TrackingStore,
        kills: int,
        due: float,
    ):
        """The incident: a stale completed clock plus repeated kills fired a review per boot.

        Each kill must retry sooner than a full interval — an aborted review is
        when ops matters most — while backing off so a restart loop can't
        launch one every few minutes.
        """
        await self._seed(tracking_store, "c1", ago=30 * 3600, status=AgentRunStatus.COMPLETED)
        for i in range(kills):
            await self._seed(
                tracking_store, f"x{i}", ago=60 * (kills - i), status=AgentRunStatus.CANCELLED
            )
        assert await self._wait(settings, tracking_store) == pytest.approx(due - 60, abs=20)

    async def test_live_review_is_not_an_attempt(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        """A review still in flight is neither a success nor a failure.

        Counting it shortened the clock and painted /ops red for the whole time a
        healthy review was working.  A row orphaned by SIGKILL never reaches here
        as RUNNING — ``reap_stale_sessions`` cancels it at boot, before the loop
        starts, and CANCELLED already counts.
        """
        await self._seed(tracking_store, "r1", ago=120, status=AgentRunStatus.RUNNING)
        assert await self._wait(settings, tracking_store) == pytest.approx(
            self._INTERVAL - 120, abs=5
        )

    async def test_loop_reschedules_from_the_run_it_just_made(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        """The in-process half of the fix: a review's outcome sets the next wait.

        Before, the loop hardcoded a full interval after every review, so a
        two-second API failure forfeited the whole cycle of ops coverage.
        """
        await seed_session(tracking_store)
        review = AsyncMock()
        waits = await _drive_ops_loop(
            _make_manager(_signed_in(settings), tracking_store), review, lambda: review.called
        )
        assert waits == ["ops_loop_started", "ops_loop_scheduled"]


async def _drive_ops_loop(
    manager: StrategyManager, review: AsyncMock, until: Callable[[], bool]
) -> list[str]:
    """Run the ops loop, waking at once, until *until* holds; return the events
    it asked `_next_ops_wait` for."""
    waits: list[str] = []

    async def _spy(interval: float, log: object, event: str) -> float:
        waits.append(event)
        return 0.01 if event == "ops_loop_started" else 3600.0

    with (
        patch("printer.agents.background.ops_monitor.maybe_ops_review", review),
        patch.object(manager, "_next_ops_wait", side_effect=_spy),
    ):
        manager._ops_loop.start(manager._shared_ops_loop(), name="test-ops")
        async with asyncio.timeout(2):
            while not until():
                await asyncio.sleep(0.01)
        await manager._ops_loop.stop()
    return waits


class TestOpsIdleGate:
    """The scheduled loop skips a review while no session was live in its window."""

    async def test_an_idle_store_skips_and_waits_out_the_interval(
        self, tracking_store: TrackingStore
    ) -> None:
        # An interval short enough to watch the loop wake from it a second time.
        manager = _make_manager(make_settings(ops_monitor_interval_hours=0.00001), tracking_store)
        review = AsyncMock()
        with structlog.testing.capture_logs() as logs:
            waits = await _drive_ops_loop(
                manager, review, lambda: sum(e["event"] == "ops_skipped" for e in logs) >= 2
            )
        review.assert_not_called()
        # Each skip waited the interval itself, never the schedule's retry clock.
        assert waits == ["ops_loop_started"]
        skip = next(e for e in logs if e["event"] == "ops_skipped")
        assert (skip["reason"], skip["log_level"]) == ("no_live_sessions", "info")

    async def test_reviews_after_every_session_auto_stopped(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        """When its one sign-in fails, every session auto-stops at once; the review
        after the last completed one is where the cause gets found."""
        await seed_ops_attempt(
            tracking_store, "c1", ago=timedelta(hours=10), status=AgentRunStatus.COMPLETED
        )
        for _ in range(2):
            await seed_stopped_session(tracking_store, reason=StopReason.AUTO_STOP_FAILURES)
        review = AsyncMock()
        manager = _make_manager(_signed_in(settings), tracking_store)
        await _drive_ops_loop(manager, review, lambda: review.called)
        review.assert_awaited_once()

    async def test_a_manual_run_reviews_an_idle_store(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        manager = _make_manager(_signed_in(settings), tracking_store)
        review = AsyncMock()
        with patch("printer.agents.background.ops_monitor.maybe_ops_review", review):
            assert await manager.trigger_ops_run()
            assert manager._manual_ops_task is not None
            await manager._manual_ops_task
        review.assert_awaited_once()


NO_OPS_SIGN_IN = "No model is signed in for the ops monitor to run on: run uv run printer setup."


class TestOpsSignIn:
    """The ops monitor runs on a harness that's signed in; with none, it doesn't run."""

    async def test_with_none_the_schedule_skips_and_says_why(
        self, tracking_store: TrackingStore
    ) -> None:
        await seed_session(tracking_store)
        manager = _make_manager(
            confined_settings(ops_monitor_interval_hours=0.00001), tracking_store
        )
        review = AsyncMock()
        with structlog.testing.capture_logs() as logs:
            waits = await _drive_ops_loop(
                manager, review, lambda: sum(e["event"] == "ops_skipped" for e in logs) >= 2
            )
        review.assert_not_called()
        # A skip makes no failed attempt, so no retry clock: it waits the interval.
        assert waits == ["ops_loop_started"]
        skip = next(e for e in logs if e["event"] == "ops_skipped")
        assert (skip["reason"], skip["log_level"]) == ("no_model_sign_in", "info")

    async def test_with_none_a_manual_run_is_refused(self, tracking_store: TrackingStore) -> None:
        manager = _make_manager(confined_settings(), tracking_store)
        with pytest.raises(StartRefusedError) as refused:
            await manager.trigger_ops_run()
        assert str(refused.value) == NO_OPS_SIGN_IN
        assert manager._manual_ops_task is None

    @pytest.mark.parametrize(
        ("claude", "harness"),
        [
            # Signed in to both: on Claude.
            (True, AgentHarnessType.CLAUDE_AGENT_SDK),
            (False, AgentHarnessType.CUSTOM_OPENAI),
        ],
        ids=["claude-and-chatgpt", "chatgpt-only"],
    )
    async def test_a_review_runs_on_the_signed_in_harness(
        self, tracking_store: TrackingStore, claude: bool, harness: AgentHarnessType
    ) -> None:
        settings = confined_settings(**({"anthropic_api_key": "sk"} if claude else {}))
        manager = _make_manager(settings, tracking_store)
        manager.openai_auth = _plan()
        review = AsyncMock()
        with patch("printer.agents.background.ops_monitor.maybe_ops_review", review):
            assert await manager.trigger_ops_run()
            assert manager._manual_ops_task is not None
            await manager._manual_ops_task
        assert review.await_args is not None
        assert review.await_args.kwargs["harness"] is harness


class TestConcurrentStarts:
    """From source a fresh start asks Claude Code's CLI, an await: two quick starts
    of one strategy, or two quick Run Nows, still make one session or one review."""

    async def test_two_starts_make_one_session(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        manager = _make_manager(settings, tracking_store)

        async def slow_answer() -> None:
            await asyncio.sleep(0.05)

        with (
            patch.object(manager.claude_code, "_ask", slow_answer),
            patch("printer.core.manager.run_strategy_loop", new_callable=AsyncMock),
        ):
            first, second = await asyncio.gather(
                manager.start_strategy("noop"),
                manager.start_strategy("noop"),
                return_exceptions=True,
            )
        started = [r for r in (first, second) if isinstance(r, str)]
        refused = [r for r in (first, second) if isinstance(r, StartRefusedError)]
        assert len(started) == 1
        assert [str(r) for r in refused] == ["Strategy 'noop' is already running"]
        assert await tracking_store.count_sessions() == 1
        await manager.force_stop_all()

    async def test_two_run_nows_make_one_review(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        manager = _make_manager(settings, tracking_store)

        async def slow_yes() -> bool:
            await asyncio.sleep(0.05)
            return True

        review = AsyncMock()
        with (
            patch.object(manager.claude_code, "_ask", slow_yes),
            patch("printer.agents.background.ops_monitor.maybe_ops_review", review),
        ):
            started = await asyncio.gather(manager.trigger_ops_run(), manager.trigger_ops_run())
            assert sorted(started) == [False, True]
            assert manager._manual_ops_task is not None
            await manager._manual_ops_task
        review.assert_awaited_once()


class TestOpsOnTheMachinesLogin:
    """From source, the machine's own Claude Code login is the person's, for their own
    work: an ops review started by hand takes it only when nothing was given to Printer,
    a scheduled one never, while a Claude strategy the person starts still runs on it."""

    @pytest.mark.parametrize(
        ("plan", "harness"),
        [(True, AgentHarnessType.CUSTOM_OPENAI), (False, AgentHarnessType.CLAUDE_AGENT_SDK)],
        ids=["chatgpt-given", "nothing-given"],
    )
    async def test_the_ops_monitor_takes_it_last(
        self,
        settings: Settings,
        tracking_store: TrackingStore,
        plan: bool,
        harness: AgentHarnessType,
    ) -> None:
        manager = _make_manager(settings, tracking_store)
        if plan:
            manager.openai_auth = _plan()
        review = AsyncMock()
        with (
            patch.object(manager.claude_code, "_ask", AsyncMock(return_value=True)),
            patch("printer.agents.background.ops_monitor.maybe_ops_review", review),
            patch("printer.core.manager.run_strategy_loop", new_callable=AsyncMock),
        ):
            assert await manager.start_strategy("example-crypto-trader")
            assert await manager.trigger_ops_run()
            assert manager._manual_ops_task is not None
            await manager._manual_ops_task
        assert review.await_args is not None
        assert review.await_args.kwargs["harness"] is harness
        await manager.force_stop_all()

    async def test_a_scheduled_review_never_takes_it(self, tracking_store: TrackingStore) -> None:
        await seed_session(tracking_store)
        manager = _make_manager(make_settings(ops_monitor_interval_hours=0.00001), tracking_store)
        review = AsyncMock()
        with (
            patch.object(manager.claude_code, "_ask", AsyncMock(return_value=True)),
            structlog.testing.capture_logs() as logs,
        ):
            await _drive_ops_loop(
                manager, review, lambda: any(e["event"] == "ops_skipped" for e in logs)
            )
        review.assert_not_called()
        skip = next(e for e in logs if e["event"] == "ops_skipped")
        assert skip["reason"] == "no_model_sign_in"


def _plan() -> FakeOpenAIAuth:
    plan = FakeOpenAIAuth()
    plan.state = AuthStatus("ChatGPT plan", "available", "Using ChatGPT plan (a@b.test)")
    return plan


def _memory_sample(**fields: object) -> MemorySample:
    base: dict[str, object] = {
        "rss_bytes": 1_500_000_000,
        "swap_bytes": 0,
        "peak_rss_bytes": 1_600_000_000,
        "ceiling_source": "host",
        "ceiling_bytes": 4_000_000_000,
        "available_bytes": 2_800_000_000,
        "swap_used_bytes": 0,
        "swap_total_bytes": 0,
        "container_anon_bytes": 900_000_000,
        "oom_kills": 0,
    }
    return MemorySample(**(base | fields))  # type: ignore[arg-type]


class TestMemoryCheck:
    """The memory watch: thin headroom warns and near-exhaustion is critical, so an
    OOM loop doesn't run with nothing alerting on it."""

    @staticmethod
    def _run(manager: StrategyManager, sample: MemorySample, *, reset_ok: bool = True) -> None:
        with (
            patch("printer.core.manager.sample_memory", return_value=sample),
            patch("printer.core.manager.reset_peak_rss", return_value=reset_ok),
        ):
            manager._check_memory(structlog.get_logger())

    def _check(self, settings: Settings, store: TrackingStore, **fields: object) -> Mock:
        manager = _make_manager(settings, store)
        manager.alert_manager.send_nowait = Mock()  # type: ignore[method-assign]
        self._run(manager, _memory_sample(**fields))
        return manager.alert_manager.send_nowait

    async def test_healthy_headroom_is_quiet(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        send = self._check(settings, tracking_store, available_bytes=2_800_000_000)
        send.assert_not_called()

    async def test_thin_headroom_warns(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        send = self._check(settings, tracking_store, available_bytes=400_000_000)  # 10%
        send.assert_called_once()
        assert send.call_args[0][0] is AlertEvent.MEMORY_PRESSURE
        assert send.call_args.kwargs["severity"] == "warning"

    async def test_near_exhaustion_is_critical(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        send = self._check(settings, tracking_store, available_bytes=200_000_000)  # 5%
        send.assert_called_once()
        assert send.call_args.kwargs["severity"] == "critical"

    async def test_unmeasurable_never_alerts(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        """A macOS dev box has no MemAvailable — that must not read as 0% free."""
        send = self._check(settings, tracking_store, available_bytes=None)
        send.assert_not_called()

    async def test_unknown_limit_never_alerts(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        send = self._check(
            settings,
            tracking_store,
            available_bytes=100_000_000,
            ceiling_source=None,
            ceiling_bytes=None,
        )
        send.assert_not_called()

    async def test_sample_logs_every_field(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        manager = _make_manager(settings, tracking_store)
        with structlog.testing.capture_logs() as logs:
            self._run(manager, _memory_sample(swap_bytes=40_000_000))
        (line,) = [entry for entry in logs if entry["event"] == "memory_sample"]
        assert {k: line[k] for k in line if k not in ("event", "log_level")} == {
            "rss_mb": 1500,
            "swap_mb": 40,
            "peak_rss_mb": 1600,
            "ceiling": "host",
            "ceiling_mb": 4000,
            "available_mb": 2800,
            "available_pct": 70.0,
            "swap_used_mb": 0,
            "swap_total_mb": 0,
            "container_anon_mb": 900,
            "oom_kills": 0,
        }

    async def test_peak_is_dropped_after_a_failed_reset(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        """Without a reset, VmHWM is the lifetime peak, not this interval's."""
        manager = _make_manager(settings, tracking_store)
        with structlog.testing.capture_logs() as logs:
            for _ in range(3):
                self._run(manager, _memory_sample(), reset_ok=False)
        peaks = [entry["peak_rss_mb"] for entry in logs if entry["event"] == "memory_sample"]
        # The first reading follows process start, which counts as a reset.
        assert peaks == [1600, None, None]
        assert sum(entry["event"] == "peak_rss_reset_unavailable" for entry in logs) == 1

    async def test_peak_resets_through_the_fd_start_opened(self, settings: Settings) -> None:
        """A non-dumpable server can't open clear_refs by path, only through the fd
        start opened before the prctl."""
        r, w = os.pipe()
        manager = StrategyManager(settings, credentials={}, refused_keys={}, clear_refs_fd=w)
        try:
            with patch("printer.core.manager.sample_memory", return_value=_memory_sample()):
                manager._check_memory(structlog.get_logger())
            assert os.read(r, 8) == b"5"
        finally:
            os.close(r)
            os.close(w)

    @pytest.mark.parametrize(
        ("swap_used", "swap_total", "clause"),
        [
            (0, 0, None),
            (0, 4_000_000_000, "Swap: 0.0 of 4.0 GB in use."),
            (3_900_000_000, 4_000_000_000, "Swap: 3.9 of 4.0 GB in use."),
            # A cgroup with unbounded swap still shows what's in use.
            (500_000_000, None, "Swap: 0.5 GB in use."),
        ],
    )
    async def test_swap_in_the_body_only_when_the_scope_has_any(
        self,
        settings: Settings,
        tracking_store: TrackingStore,
        swap_used: int,
        swap_total: int | None,
        clause: str | None,
    ) -> None:
        send = self._check(
            settings,
            tracking_store,
            available_bytes=200_000_000,
            swap_used_bytes=swap_used,
            swap_total_bytes=swap_total,
        )
        body = send.call_args[0][2]
        if clause is None:
            assert "Swap" not in body
        else:
            assert clause in body

    async def test_body_names_the_ceiling_and_printer_share(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        host = self._check(
            settings,
            tracking_store,
            rss_bytes=3_000_000_000,
            swap_bytes=4_000_000_000,
            peak_rss_bytes=3_500_000_000,
            ceiling_bytes=4_106_000_000,
            available_bytes=196_000_000,
            swap_used_bytes=3_900_000_000,
            swap_total_bytes=4_000_000_000,
        )
        assert host.call_args[0][2] == (
            "Only 5% of host RAM is available (196 of 4106 MB). Swap: 3.9 of 4.0 GB in use. "
            "Printer: 3.0 GB resident + 4.0 GB swapped (peak 3.5 GB since the last reading)."
        )
        cgroup = self._check(
            settings,
            tracking_store,
            rss_bytes=2_600_000_000,
            peak_rss_bytes=2_800_000_000,
            ceiling_source="cgroup",
            ceiling_bytes=3_221_000_000,
            available_bytes=161_000_000,
        )
        assert cgroup.call_args[0][2] == (
            "Only 5% of the container's 3221 MB limit is available (161 MB). "
            "Printer: 2.6 GB resident (peak 2.8 GB since the last reading)."
        )

    async def test_rising_oom_kills_alert_once(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        """The counter starts at 0 with the container, so a kill before the first
        reading alerts too; a flat count doesn't re-alert."""
        manager = _make_manager(settings, tracking_store)
        send = Mock()
        manager.alert_manager.send_nowait = send  # type: ignore[method-assign]
        for kills in (1, 1, 3):
            self._run(manager, _memory_sample(oom_kills=kills))

        oom_calls = [c for c in send.call_args_list if c[0][0] is AlertEvent.OOM_KILL]
        assert len(oom_calls) == 2
        assert "killed 1 process(es)" in oom_calls[0][0][2]
        assert "killed 2 process(es)" in oom_calls[1][0][2]
        assert all(c.kwargs["severity"] == "critical" for c in oom_calls)
        assert all(c.kwargs["skip_cooldown"] is True for c in oom_calls)

    @pytest.mark.parametrize("kill_first", [False, True])
    async def test_oom_kill_alert_is_not_suppressed_by_a_memory_pressure_page(
        self, tracking_store: TrackingStore, kill_first: bool
    ) -> None:
        """Host RAM nearly gone is exactly when both fire; each must land."""
        from tests.helpers import make_settings

        settings = make_settings(alert_webhook_url="https://hooks.slack.com/services/T/B/X")
        manager = _make_manager(settings, tracking_store)
        critical = {"available_bytes": 200_000_000}
        samples = (
            [_memory_sample(oom_kills=1), _memory_sample(oom_kills=1, **critical)]
            if kill_first
            else [_memory_sample(**critical), _memory_sample(oom_kills=1, **critical)]
        )
        with patch.object(
            httpx.AsyncClient, "post", new_callable=AsyncMock, return_value=mock_response(200)
        ) as post:
            for sample in samples:
                self._run(manager, sample)
                await asyncio.gather(*manager.alert_manager._tasks)
        titles = sorted(call.kwargs["json"]["text"].split("\n")[0] for call in post.call_args_list)
        assert len(titles) == 2
        assert any("Memory pressure" in t for t in titles)
        assert any("Process killed for memory" in t for t in titles)
        await manager.alert_manager.close()


@pytest.mark.usefixtures("wait_clock")
class TestDeleteSession:
    """delete_session flattens the book before wiping it — a live broker position
    must never outlive the ledger rows that record it."""

    _RECON = "printer.core.reconciliation.run_reconciliation"
    _SETTLE = "printer.core.manager._SETTLE_SECONDS"

    async def test_unknown_session_returns_none(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        manager = _make_manager(settings, tracking_store)
        assert await manager.delete_session("does-not-exist") is None

    async def test_running_session_refused(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        manager = _make_manager(settings, tracking_store)
        sid = uuid.uuid4().hex[:16]
        await tracking_store.create_session(sid, "test-strategy", "claude_agent_sdk", "opus")
        await tracking_store.mark_session_running(sid)
        assert await manager.delete_session(sid) is None
        assert await tracking_store.get_session(sid) is not None

    async def test_a_session_just_stopped_is_deleted(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        manager = _make_manager(settings, tracking_store)
        sid = await start_then_stop(manager, "noop")
        result = await manager.delete_session(sid)
        assert result == LiquidationResult(closed=0, cancel_failed=[], close_failed={})
        assert await tracking_store.get_session(sid) is None

    async def test_flat_session_deleted(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        manager = _make_manager(settings, tracking_store)
        sid = await seed_stopped_session(tracking_store)
        with patch(self._RECON, new_callable=AsyncMock):
            result = await manager.delete_session(sid)
        assert result == LiquidationResult(closed=0, cancel_failed=[], close_failed={})
        assert await tracking_store.get_session(sid) is None

    async def test_positions_closed_then_deleted(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        manager = _make_manager(settings, tracking_store)
        sid = await seed_stopped_session(tracking_store)
        await seed_position(tracking_store, sid, "AAPL", "10", "100.00", "0")
        broker = cast(AsyncMock, manager._get_reconcile_brokers()[BrokerName.ALPACA])

        with patch(self._RECON, new_callable=AsyncMock):
            result = await manager.delete_session(sid)

        assert result is not None and result.closed == 1
        broker.close_position.assert_awaited_once()
        assert await tracking_store.get_session(sid) is None

    async def test_close_failure_blocks_deletion(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        """A server error closing a position leaves the session — and its ledger —
        intact, so the operator can retry rather than lose the record."""
        from printer.brokers.alpaca.client import AlpacaAPIError

        manager = _make_manager(settings, tracking_store)
        sid = await seed_stopped_session(tracking_store)
        await seed_position(tracking_store, sid, "AAPL", "10", "100.00", "0")
        broker = cast(AsyncMock, manager._get_reconcile_brokers()[BrokerName.ALPACA])
        broker.error_types = (AlpacaAPIError,)
        broker.error_status_code = lambda e: e.status_code
        broker.close_position = AsyncMock(side_effect=AlpacaAPIError(500, "something broke"))

        with patch(self._RECON, new_callable=AsyncMock):
            result = await manager.delete_session(sid)

        assert result is not None and result.close_failed == {"AAPL": None}
        assert await tracking_store.get_session(sid) is not None

    async def test_failed_close_the_reconcile_flattens_allows_deletion(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        """A close that fails because its market settled doesn't block the delete once
        the reconcile books the settlement."""
        manager = _make_manager(settings, tracking_store)
        sid = await seed_stopped_session(tracking_store)
        await seed_position(tracking_store, sid, "AAPL", "10", "100.00", "0")
        broker = cast(AsyncMock, manager._get_reconcile_brokers()[BrokerName.ALPACA])
        broker.close_position = AsyncMock(side_effect=RuntimeError("market closed"))

        async def settle(*_a: object, **_kw: object) -> None:
            if broker.close_position.await_count:
                await seed_position(tracking_store, sid, "AAPL", "0", "100.00", "0")

        with patch(self._RECON, new=settle):
            result = await manager.delete_session(sid)

        assert result == LiquidationResult(closed=1, cancel_failed=[], close_failed={})
        assert await tracking_store.get_session(sid) is None

    async def test_cancel_failure_blocks_deletion(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        """Resting orders that won't cancel abort the delete before any close is
        attempted — closing into a live order could oversell."""
        from printer.brokers.alpaca.client import AlpacaAPIError

        manager = _make_manager(settings, tracking_store)
        sid = await seed_stopped_session(tracking_store)
        await tracking_store.record_session_order(
            order_id="ord-1",
            client_order_id="coid-1",
            session_id=sid,
            strategy_name="test-strategy",
            symbol="AAPL",
            side="buy",
            qty=Decimal("5"),
            order_type="limit",
            limit_price=Decimal("150.00"),
        )
        broker = cast(AsyncMock, manager._get_reconcile_brokers()[BrokerName.ALPACA])
        broker.error_types = (AlpacaAPIError,)
        broker.error_status_code = lambda e: e.status_code
        broker.cancel_order = AsyncMock(side_effect=AlpacaAPIError(500, "nope"))

        result = await manager.delete_session(sid)

        # cancel_session_orders reports the symbol whose order wouldn't cancel.
        assert result is not None and result.cancel_failed == ["AAPL"]
        assert await tracking_store.get_session(sid) is not None

    @pytest.mark.parametrize("cancel_status", [404, 422])
    @pytest.mark.parametrize(
        ("grace", "deleted"), [(timedelta(0), True), (None, False)], ids=["after", "within"]
    )
    async def test_already_gone_order_does_not_block_deletion(
        self,
        settings: Settings,
        tracking_store: TrackingStore,
        monkeypatch: pytest.MonkeyPatch,
        grace: timedelta | None,
        deleted: bool,
        cancel_status: int,
    ) -> None:
        """A cancel that 404s or 422s means the order is already gone or ending, not
        a failure. The broker no longer has it (a paper account reset), so its fetch
        404s too: once past the read-lag grace, the real pass records it canceled and
        the session deletes. Within the grace it is still working, and the delete
        waits."""
        from printer.support import retry

        if grace is not None:
            monkeypatch.setattr(retry, "ORDER_READ_LAG_GRACE", grace)
        manager = _make_manager(settings, tracking_store)
        sid = await seed_stopped_session(tracking_store)
        for oid, sym in (("ord-404", "AAPL"), ("ord-ok", "MSFT")):
            await tracking_store.record_session_order(
                order_id=oid,
                client_order_id=f"coid-{oid}",
                session_id=sid,
                strategy_name="test-strategy",
                symbol=sym,
                side="buy",
                qty=Decimal("5"),
                order_type="limit",
                limit_price=Decimal("150.00"),
            )

        async def cancel(order_id: str, *, symbol: str) -> None:
            if order_id == "ord-404":
                raise AlpacaAPIError(cancel_status, "order not found or not cancelable")

        async def get_order(order_id: str) -> Order:
            if order_id == "ord-404":
                raise AlpacaAPIError(404, "order not found")
            return Order(
                id=order_id,
                symbol="MSFT",
                qty=Decimal("5"),
                filled_qty=Decimal("0"),
                side=OrderSide.BUY,
                order_type=OrderType.LIMIT,
                time_in_force=TimeInForce.DAY,
                status=OrderStatus.CANCELED,
            )

        broker = cast(AsyncMock, manager._get_reconcile_brokers()[BrokerName.ALPACA])
        broker.error_types = (AlpacaAPIError,)
        broker.error_status_code = lambda e: e.status_code
        broker.cancel_order = AsyncMock(side_effect=cancel)
        broker.get_orders_since = AsyncMock(return_value=[])
        broker.get_order = AsyncMock(side_effect=get_order)

        with patch(self._SETTLE, 0.3):
            result = await manager.delete_session(sid)

        assert result is not None and result.cancel_failed == []
        assert {c.args[0] for c in broker.cancel_order.await_args_list} == {"ord-404", "ord-ok"}
        assert result.still_working == ([] if deleted else ["AAPL"])
        assert (await tracking_store.get_session(sid) is None) is deleted

    async def test_delete_refuses_while_an_order_still_works(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        """A cancel the broker took but that hasn't shown as ended keeps the
        session: a later fill is booked to it instead of to no session."""
        manager = _make_manager(settings, tracking_store)
        sid = await seed_stopped_session(tracking_store)
        await tracking_store.record_session_order(
            order_id="ord-1",
            client_order_id="coid-1",
            session_id=sid,
            strategy_name="test-strategy",
            symbol="AAPL",
            side="buy",
            qty=Decimal("5"),
            order_type="limit",
            limit_price=Decimal("150.00"),
        )
        broker = cast(AsyncMock, manager._get_reconcile_brokers()[BrokerName.ALPACA])
        broker.cancel_order = AsyncMock(return_value=None)

        with patch(self._RECON, new_callable=AsyncMock), patch(self._SETTLE, 0.3):
            result = await manager.delete_session(sid)

        assert result == LiquidationResult(
            closed=0, cancel_failed=[], close_failed={}, still_working=["AAPL"]
        )
        assert await tracking_store.get_session(sid) is not None

    async def test_a_resting_order_alone_is_deleted_once_its_cancel_ends(
        self, settings: Settings, tracking_store: TrackingStore, wait_clock: _WaitClock
    ) -> None:
        """The broker reads a cancel as pending for a moment: the teardown waits for it
        to end, so a session holding only a resting order deletes in one call."""
        manager = _make_manager(settings, tracking_store)
        sid = await seed_stopped_session(tracking_store, market=MarketType.STOCKS)
        await tracking_store.record_session_order(
            order_id="ord-1",
            client_order_id=f"ptr-{sid[:8]}-ord-1",
            session_id=sid,
            strategy_name="test-strategy",
            symbol="AAPL",
            side="buy",
            qty=Decimal("5"),
            order_type="limit",
            limit_price=Decimal("150.00"),
        )
        cancelled_at: list[float] = []

        def read(order_id: str) -> Order:
            ended = bool(cancelled_at) and wait_clock.now - cancelled_at[0] >= 0.5
            return Order(
                id=order_id,
                symbol="AAPL",
                qty=Decimal("5"),
                filled_qty=ZERO,
                side=OrderSide.BUY,
                order_type=OrderType.LIMIT,
                time_in_force=TimeInForce.DAY,
                limit_price=Decimal("150.00"),
                status=OrderStatus.CANCELED if ended else OrderStatus.PENDING_CANCEL,
            )

        broker = cast(AsyncMock, manager._get_reconcile_brokers()[BrokerName.ALPACA])
        broker.cancel_order = AsyncMock(
            side_effect=lambda *_a, **_kw: cancelled_at.append(wait_clock.now)
        )
        broker.get_order = AsyncMock(side_effect=read)
        broker.get_orders_since = AsyncMock(side_effect=lambda *_a, **_kw: [read("ord-1")])

        with patch(self._SETTLE, 3.0):
            result = await manager.delete_session(sid)

        assert result == LiquidationResult(closed=0, cancel_failed=[], close_failed={})
        assert await tracking_store.get_session(sid) is None

    async def test_unfilled_close_blocks_deletion(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        """A close order that is accepted but never fills leaves its position open.
        Deleting then would wipe the ledger for a position the broker still holds."""
        manager = _make_manager(settings, tracking_store)
        sid = await seed_stopped_session(tracking_store)
        await seed_position(tracking_store, sid, "AAPL", "10", "100.00", "0")

        broker = cast(AsyncMock, manager._get_reconcile_brokers()[BrokerName.ALPACA])
        broker.close_position = AsyncMock(
            side_effect=functools.partial(close_receipt, filled=False)
        )

        # Reconciliation patched out — nothing flattens the book.
        with (
            patch(self._RECON, new_callable=AsyncMock),
            patch(self._SETTLE, 0.3),
        ):
            result = await manager.delete_session(sid)

        assert result is not None and result.left_open == {"AAPL": Decimal("10")}
        assert await tracking_store.get_session(sid) is not None

    @pytest.mark.parametrize("delete", [True, False], ids=["delete", "liquidate"])
    async def test_a_fill_after_the_closes_were_sized_is_named(
        self, settings: Settings, tracking_store: TrackingStore, delete: bool
    ) -> None:
        """A resting order whose fill lands only while the teardown waits for its cancel
        leaves a position in a book that held none: the teardown's final read names it,
        so a liquidation reports it and a delete refuses."""
        manager = _make_manager(settings, tracking_store)
        sid = await seed_stopped_session(tracking_store)
        await tracking_store.record_session_order(
            order_id="ord-1",
            client_order_id="coid-1",
            session_id=sid,
            strategy_name="test-strategy",
            symbol="AAPL",
            side="buy",
            qty=Decimal("5"),
            order_type="limit",
            limit_price=Decimal("150.00"),
        )
        broker = cast(AsyncMock, manager._get_reconcile_brokers()[BrokerName.ALPACA])
        broker.cancel_order = AsyncMock(return_value=None)
        passes = itertools.count()

        async def fill_on_the_second_pass(*_a: object, **_kw: object) -> None:
            if next(passes) == 1:
                vbook = tracking_store.virtual_book
                await vbook.record_fill("ord-1", Decimal("5"), Decimal("150"))
                await vbook.record_order_status("ord-1", "filled")

        run = manager.delete_session if delete else manager.liquidate_session
        with patch(self._RECON, side_effect=fill_on_the_second_pass), patch(self._SETTLE, 3.0):
            result = await run(sid)

        assert result == LiquidationResult(
            closed=0, cancel_failed=[], close_failed={}, left_open={"AAPL": Decimal("5")}
        )
        broker.close_position.assert_not_awaited()
        assert await tracking_store.get_session(sid) is not None

    async def test_resumed_during_teardown_is_not_deleted(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        """Teardown spans broker round-trips; a resume in that window must not be
        reported as a successful delete."""
        manager = _make_manager(settings, tracking_store)
        sid = await seed_stopped_session(tracking_store)

        with patch(self._RECON, new_callable=AsyncMock):
            # Flip the session back to running just before the delete lands.
            real_positions = manager._store.virtual_book.get_positions

            async def flip(s_id: str):
                await tracking_store.mark_session_running(s_id)
                return await real_positions(s_id)

            with patch.object(manager._store.virtual_book, "get_positions", side_effect=flip):
                result = await manager.delete_session(sid)

        assert result is None
        assert await tracking_store.get_session(sid) is not None


class TestApiSpendAlert:
    """One webhook alert per UTC day once the day's spend on runs billed to an API key
    reaches the threshold. Inert without the threshold."""

    _DAY = datetime(2026, 12, 14, tzinfo=UTC)

    @staticmethod
    async def _bill(store: TrackingStore, run_id: str, started: datetime, cost: str) -> None:
        from printer.tracking._runs import TokenMetrics
        from tests.helpers import record_agent_run

        await record_agent_run(
            store,
            run_id=run_id,
            agent_type=AgentRole.AGENT,
            session_id=None,
            cycle_id=None,
            started_at=started,
            ended_at=started,
            duration_ms=1,
            status=AgentRunStatus.COMPLETED.value,
            token_metrics=TokenMetrics(cost_usd=Decimal(cost), billed=True),
        )

    @staticmethod
    async def _check_at(
        manager: StrategyManager, at: datetime, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from tests.helpers import frozen_datetime

        monkeypatch.setattr("printer.core.manager.datetime", frozen_datetime(at))
        monkeypatch.setattr("printer.support.alerts.datetime", frozen_datetime(at))
        await manager._check_api_spend()
        await manager.alert_manager.close()  # drain the fire-and-forget send

    async def test_fires_once_per_utc_day(
        self, tracking_store: TrackingStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from tests.helpers import make_settings

        settings = make_settings(
            anthropic_api_key="sk-ant-api03-fake", daily_api_spend_alert_usd="10"
        )
        manager = _make_manager(settings, tracking_store)
        manager.alert_manager = AlertManager("https://hooks.slack.com/services/T/B/X")
        day = self._DAY
        await self._bill(tracking_store, "d1-a", day + timedelta(hours=1), "6")
        posted = httpx.Response(200, request=httpx.Request("POST", "https://x.test"))

        with (
            patch.object(httpx.AsyncClient, "post", AsyncMock(return_value=posted)) as post,
            structlog.testing.capture_logs() as logs,
        ):
            await self._check_at(manager, day + timedelta(hours=2), monkeypatch)
            assert post.call_count == 0  # $6 is under $10
            await self._bill(tracking_store, "d1-b", day + timedelta(hours=3), "5")
            for hour in (4, 5, 23):
                await self._check_at(manager, day + timedelta(hours=hour), monkeypatch)
            assert post.call_count == 1
            assert "$11.00" in post.call_args.kwargs["json"]["text"]

            next_day = day + timedelta(days=1)
            await self._check_at(manager, next_day + timedelta(minutes=5), monkeypatch)
            assert post.call_count == 1  # yesterday's spend doesn't count
            await self._bill(tracking_store, "d2-a", next_day + timedelta(hours=1), "12")
            for hour in (2, 3):
                await self._check_at(manager, next_day + timedelta(hours=hour), monkeypatch)
            assert post.call_count == 2
        # Logged once per crossed day, not every tick after it.
        assert [e["event"] for e in logs].count("api_spend_high") == 2

    async def test_fires_for_a_billed_openai_key_alone(
        self, tracking_store: TrackingStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """custom_openai on an API key bills per token too, with no Anthropic key set."""
        from printer.config import CustomOpenAISettings, OpenAIAuthMode
        from tests.helpers import make_settings

        settings = make_settings(
            custom_openai=CustomOpenAISettings(auth_mode=OpenAIAuthMode.API_KEY, api_key="sk-x"),
            daily_api_spend_alert_usd="10",
        )
        manager = _make_manager(settings, tracking_store)
        manager.alert_manager.send_nowait = Mock()  # type: ignore[method-assign]
        await self._bill(tracking_store, "gpt", self._DAY + timedelta(hours=1), "12")

        await self._check_at(manager, self._DAY + timedelta(hours=2), monkeypatch)

        manager.alert_manager.send_nowait.assert_called_once()
        title, body = manager.alert_manager.send_nowait.call_args.args[1:3]
        assert "Claude" not in title + body
        assert "$12.00" in body

    async def test_inert_without_the_threshold(
        self, tracking_store: TrackingStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from tests.helpers import make_settings

        manager = _make_manager(make_settings(anthropic_api_key="sk-ant-x"), tracking_store)
        query = AsyncMock()
        monkeypatch.setattr(tracking_store, "billed_cost_since", query)

        await self._check_at(manager, self._DAY + timedelta(hours=2), monkeypatch)

        query.assert_not_awaited()

    async def test_unbilled_spend_never_alerts(
        self, tracking_store: TrackingStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Subscription and ChatGPT-plan runs aren't billed, so they count for nothing."""
        from printer.tracking._runs import TokenMetrics
        from tests.helpers import make_settings, record_agent_run

        manager = _make_manager(make_settings(daily_api_spend_alert_usd="1"), tracking_store)
        manager.alert_manager.send_nowait = Mock()  # type: ignore[method-assign]
        started = self._DAY + timedelta(hours=1)
        await record_agent_run(
            tracking_store,
            run_id="plan",
            agent_type=AgentRole.AGENT,
            session_id=None,
            cycle_id=None,
            started_at=started,
            ended_at=started,
            duration_ms=1,
            status=AgentRunStatus.COMPLETED.value,
            token_metrics=TokenMetrics(cost_usd=Decimal("50"), billed=False),
        )

        await self._check_at(manager, self._DAY + timedelta(hours=2), monkeypatch)

        manager.alert_manager.send_nowait.assert_not_called()

    async def test_snapshot_loop_runs_the_check(
        self, settings: Settings, tracking_store: TrackingStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        manager = _make_manager(settings, tracking_store)
        checked = asyncio.Event()

        async def _check() -> None:
            checked.set()

        monkeypatch.setattr("printer.core.manager._SNAPSHOT_INTERVAL", 0.01)
        monkeypatch.setattr(manager, "_check_api_spend", _check)
        manager._start_snapshot_loop()
        try:
            await asyncio.wait_for(checked.wait(), timeout=2)
        finally:
            await manager._stop_snapshot_loop()

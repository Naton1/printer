"""McpHost lifecycle: the built HTTP app carries the wiring prod depends on."""

from __future__ import annotations

import contextlib
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import MagicMock

import pytest
from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport
from fastmcp.server.http import StreamableHTTPASGIApp
from starlette.routing import Route

from printer.brokers.kalshi.simulated import SimulatedKalshiBroker
from printer.config import Settings
from printer.mcp.host import SESSION_IDLE_TIMEOUT_SECONDS, McpHost
from printer.support.alerts import AlertEvent, AlertManager
from printer.support.credentials import Credential, Credentials
from printer.support.documents import DocumentConverter
from printer.support.types import AgentHarnessType, MarketType
from printer.tracking.store import TrackingStore
from tests.agent_fakes import FakeOpenAIAuth
from tests.helpers import (
    loopback_socket,
    make_kalshi_settings,
    mcp_client_roundtrip,
    production_mcp,
    running_mcp_server,
)


async def test_http_app_runs_the_session_idle_timeout(tracking_store: TrackingStore) -> None:
    """fastmcp 4 defaults the idle timeout to None, and the Claude CLI never
    DELETEs its MCP session — without a bound, abandoned sessions accumulate
    to the SDK's 10k cap and every new agent run gets a 503. Pin that the
    host's timeout reaches the live session manager."""
    settings = Settings()
    host = McpHost(
        settings,
        tracking_store,
        credentials={},
        openai_auth=FakeOpenAIAuth(),
        documents=DocumentConverter(settings),
    )
    await host.start(mcp_http_url="http://127.0.0.1:0/mcp/")
    try:
        app = host.http_app
        # The manager is created inside the app lifespan (the dashboard drives
        # it the same way in web.py).
        async with app.router.lifespan_context(app):
            managers = [
                route.endpoint.session_manager
                for route in app.router.routes
                if isinstance(route, Route) and isinstance(route.endpoint, StreamableHTTPASGIApp)
            ]
            assert managers, "no streamable-HTTP endpoint on the MCP app"
            for manager in managers:
                assert manager is not None
                assert manager.session_idle_timeout == SESSION_IDLE_TIMEOUT_SECONDS
    finally:
        await host.stop()


async def _capabilities(client: Client[StreamableHttpTransport]) -> dict[str, Any]:
    capabilities = client.server_capabilities
    assert capabilities is not None
    return {
        "protocol": client.protocol_version,
        **capabilities.model_dump(mode="json", by_alias=True, exclude_none=True),
    }


async def test_the_simulated_venue_gets_the_store(tracking_store: TrackingStore) -> None:
    """Built without one, its broker would send paper orders to the live exchange, if
    unsigned."""
    settings = make_kalshi_settings(
        kalshi_paper_venue="simulated", kalshi_api_key_id="", kalshi_private_key=""
    )
    host = McpHost(
        settings,
        tracking_store,
        credentials={},
        openai_auth=FakeOpenAIAuth(),
        documents=DocumentConverter(settings),
    )
    await host.start(mcp_http_url="http://127.0.0.1:0/mcp/")
    try:
        assert type(host.brokers[MarketType.PREDICTION]) is SimulatedKalshiBroker
    finally:
        await host.stop()


async def test_server_capabilities_snapshot() -> None:
    """Pins what the server advertises in each protocol era, so a default a fastmcp
    release flips shows up here. On 2026-07-28 connections listen streams stay off:
    no ``listChanged``, no resource ``subscribe``."""
    sock, port = loopback_socket()
    async with production_mcp() as (mcp, _, _), running_mcp_server(mcp, sock):
        modern = await mcp_client_roundtrip(port, "unregistered", _capabilities)
        legacy = await mcp_client_roundtrip(port, "unregistered", _capabilities, mode="legacy")

    assert modern == {
        "protocol": "2026-07-28",
        "extensions": {"io.modelcontextprotocol/ui": {}},
        "logging": {},
        "prompts": {"listChanged": False},
        "resources": {"listChanged": False, "subscribe": False},
        "tools": {"listChanged": False},
    }
    assert legacy == {
        "protocol": "2025-11-25",
        "logging": {},
        "prompts": {"listChanged": True},
        "resources": {"listChanged": True, "subscribe": False},
        "tools": {"listChanged": True},
    }


@contextlib.asynccontextmanager
async def _host_over(
    tracking_store: TrackingStore,
    credentials: Credentials,
    alerts: AlertManager,
) -> AsyncIterator[McpHost]:
    """A started host over *credentials*."""
    settings = Settings()
    host = McpHost(
        settings,
        tracking_store,
        alert_manager=alerts,
        credentials={AgentHarnessType.CLAUDE_AGENT_SDK: credentials},
        openai_auth=FakeOpenAIAuth(),
        documents=DocumentConverter(settings),
    )
    await host.start(mcp_http_url="http://127.0.0.1:0/mcp/")
    try:
        yield host
    finally:
        await host.stop()


_T0 = datetime(2026, 1, 1, tzinfo=UTC)


async def _refuse(credentials: Credentials, cred: Credential) -> None:
    await credentials.mark_auth_rejected(cred, error="refused", now=_T0)


async def _readmit(credentials: Credentials, cred: Credential) -> None:
    await _refuse(credentials, cred)
    await credentials.note_success(cred, now=_T0 + timedelta(hours=3))


@pytest.mark.parametrize(
    ("drive", "event", "severity", "title", "body_bits"),
    [
        (
            _refuse,
            AlertEvent.CREDENTIALS_EXHAUSTED,
            "critical",
            "Claude Sign-in Refused",
            [
                (
                    "The provider refuses the Claude sign-in, so Claude sessions can't run "
                    "until it is fixed on claude.ai or its token is replaced."
                ),
                "a@x — since Jan 01 00:00Z: refused",
            ],
        ),
        (
            _readmit,
            AlertEvent.CREDENTIAL_RECOVERED,
            "info",
            "Claude Sign-in Back",
            ["Sign-in: a@x", "A live run succeeded after 3h 0m refused; back in service."],
        ),
    ],
)
async def test_a_refusal_and_its_end_alert_through_the_host(
    tracking_store: TrackingStore,
    drive: Callable[[Credentials, Credential], Awaitable[None]],
    event: AlertEvent,
    severity: str,
    title: str,
    body_bits: list[str],
) -> None:
    alerts = MagicMock(spec=AlertManager)
    cred = Credential(token="sk-ant-a", label="a@x")
    credentials = Credentials(cred)
    async with _host_over(tracking_store, credentials, alerts):
        await drive(credentials, cred)
    args, kwargs = alerts.send_nowait.call_args
    assert (args[0], args[1], kwargs["severity"]) == (event, title, severity)
    for bit in body_bits:
        assert bit in args[2]
    # A refusal of the sign-in keeps the cooldown; its re-admission is sent at once.
    assert kwargs.get("skip_cooldown", False) is (event is not AlertEvent.CREDENTIALS_EXHAUSTED)
    assert kwargs["link_path"] == "/ops#accounts"

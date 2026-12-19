"""Custom-harness MCP client: tool-call errors, timeouts, and recovering from a
lost fastmcp session (fastmcp never reconnects on its own)."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import httpx2
import pytest
import structlog.testing
from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from mcp.shared.exceptions import MCPError
from mcp.types import CONNECTION_CLOSED, INVALID_PARAMS, REQUEST_TIMEOUT

from printer.harnesses.custom.mcp_client import DEFAULT_CALL_TIMEOUT_S, MCPClient
from printer.mcp.tools.meta.background_tasks import MAX_WAIT_SECONDS
from tests.helpers import loopback_socket, running_mcp_server


class _FakeSession:
    """Stands in for ``fastmcp.Client``: a liveness flag, an optional call error
    (``dies`` ends the session with it, as a transport failure does), and
    enter/exit behaviour."""

    def __init__(
        self,
        call_error: Exception | None = None,
        *,
        dies: bool = False,
        connected: bool = True,
        enter_error: Exception | None = None,
        exit_error: Exception | None = None,
    ) -> None:
        self.call_error = call_error
        self.dies = dies
        self.connected = connected
        self.enter_error = enter_error
        self.exit_error = exit_error
        self.timeouts: list[float] = []
        self.enters = 0
        self.exits = 0

    def is_connected(self) -> bool:
        return self.connected

    async def __aenter__(self) -> _FakeSession:
        self.enters += 1
        await asyncio.sleep(0)  # let concurrent callers queue on the reconnect lock
        if self.enter_error is not None:
            raise self.enter_error
        return self

    async def __aexit__(self, *_: object) -> None:
        self.exits += 1
        if self.exit_error is not None:
            raise self.exit_error

    async def call_tool(self, name: str, arguments: dict[str, Any], timeout: float) -> Any:
        self.timeouts.append(timeout)
        if self.call_error is not None:
            self.connected = not self.dies
            raise self.call_error
        return SimpleNamespace(content=[], is_error=False)


def _client(current: _FakeSession, *fresh: _FakeSession) -> MCPClient:
    """An MCPClient on *current*; reconnects take the *fresh* sessions in order."""
    client = MCPClient(url="http://127.0.0.1:1/mcp", bearer_token="tok")
    client._client = current  # type: ignore[assignment]
    queue = list(fresh)
    client._new_client = lambda: queue.pop(0)  # type: ignore[assignment,method-assign,return-value]
    return client


def _session(client: MCPClient) -> object:
    return client._client


# ── Tool-call errors and timeouts ───────────────────────────────────────────


@pytest.mark.parametrize(
    ("session", "no_response"),
    [
        (_FakeSession(ToolError("bad symbol")), False),
        (_FakeSession(MCPError(INVALID_PARAMS, "bad params")), False),
        (_FakeSession(MCPError(CONNECTION_CLOSED, "SSE stream ended")), True),
        (_FakeSession(MCPError(REQUEST_TIMEOUT, "Request timed out")), True),
        (_FakeSession(MCPError(408, "Connect timeout"), dies=True), True),
        (_FakeSession(httpx2.ReadError("reset"), dies=True), True),
        (_FakeSession(RuntimeError("Client is not connected"), dies=True), True),
    ],
    ids=["tool", "invalid_params", "closed", "timeout", "408", "read_error", "not_connected"],
)
async def test_call_tool_errors_become_error_results(
    session: _FakeSession, no_response: bool
) -> None:
    """Every failure lands in an ``is_error`` result the model can read. When the
    server never answered, the text says the call may have run and the operator
    gets a transport warning."""
    with structlog.testing.capture_logs() as logs:
        result = await _client(session).call_tool("get_stock_quote", {"symbol": "AAPL"})

    assert result.is_error
    assert str(session.call_error) in result.text
    assert ("may or may not have run" in result.text) is no_response
    assert any(log["event"] == "mcp_transport_error" for log in logs) is no_response


async def test_unexpected_error_on_a_live_session_surfaces() -> None:
    """Not a lost connection — a client-side bug, so it isn't dressed as one."""
    client = _client(_FakeSession(ValueError("unparseable result")))
    with pytest.raises(ValueError, match="unparseable result"):
        await client.call_tool("get_notes", {})


async def test_blocking_calls_stretch_the_client_deadline() -> None:
    """task_status blocks up to wait_seconds (clamped to the server max) and bash /
    run_agent up to timeout_seconds — the transport deadline stretches by as much,
    or a full-length call dies at the transport."""
    session = _FakeSession()
    client = _client(session)

    await client.call_tool("task_status", {"task_id": "x", "wait_seconds": 120})
    await client.call_tool("get_notes", {})
    await client.call_tool("task_status", {"task_id": "x", "wait_seconds": 10_000})
    await client.call_tool("bash", {"command": "sleep 500", "timeout_seconds": 600})
    await client.call_tool("run_agent", {"prompt": "p", "timeout_seconds": 450})

    assert session.timeouts == [
        DEFAULT_CALL_TIMEOUT_S + 120,
        DEFAULT_CALL_TIMEOUT_S,
        DEFAULT_CALL_TIMEOUT_S + MAX_WAIT_SECONDS,
        DEFAULT_CALL_TIMEOUT_S + 600,
        DEFAULT_CALL_TIMEOUT_S + 450,
    ]


# ── Session loss and reconnect ──────────────────────────────────────────────


async def test_error_on_a_live_session_keeps_it() -> None:
    """A stream cut after the headers fails the call but leaves the session up —
    reconnecting would kill sibling calls still in flight on it."""
    live = _FakeSession(MCPError(CONNECTION_CLOSED, "SSE stream ended without a response"))
    client = _client(live)

    await client.call_tool("place_prediction_order", {})
    live.call_error = None
    await client.call_tool("get_orders", {})

    assert _session(client) is live
    assert live.exits == 0


async def test_concurrent_calls_on_a_dead_session_reconnect_once() -> None:
    dead, fresh = _FakeSession(connected=False), _FakeSession()
    client = _client(dead, fresh)  # a second reconnect would pop an empty queue

    results = await asyncio.gather(*(client.call_tool("get_notes", {}) for _ in range(5)))

    assert all(not r.is_error for r in results)
    assert (dead.timeouts, dead.exits, len(fresh.timeouts)) == ([], 1, 5)
    assert _session(client) is fresh


async def test_concurrent_calls_share_a_failed_reconnect_and_the_next_call_retries() -> None:
    dead = _FakeSession(connected=False)
    unreachable = _FakeSession(enter_error=httpx2.ConnectError("connection refused"))
    fresh = _FakeSession()
    client = _client(dead, unreachable, fresh)

    results = await asyncio.gather(*(client.call_tool("get_notes", {}) for _ in range(5)))

    assert all("was not sent" in r.text for r in results)
    assert (unreachable.enters, unreachable.exits) == (1, 1)
    assert _session(client) is dead

    retry = await client.call_tool("get_notes", {})
    assert not retry.is_error
    assert _session(client) is fresh


async def test_close_absorbs_a_dead_sessions_exit_error() -> None:
    """The failure already reached the call that hit it; it mustn't also fail the run."""
    client = _client(_FakeSession(connected=False, exit_error=httpx2.ReadError("reset")))
    await client.close()
    assert client._client is None


async def test_close_propagates_a_live_sessions_exit_error() -> None:
    client = _client(_FakeSession(exit_error=RuntimeError("teardown bug")))
    with pytest.raises(RuntimeError, match="teardown bug"):
        await client.close()


async def test_close_during_a_reconnect_exits_the_fresh_session() -> None:
    fresh = _FakeSession()
    client = _client(_FakeSession(connected=False), fresh)

    await asyncio.gather(client.call_tool("get_notes", {}), client.close())

    assert fresh.exits == 1
    assert client._client is None


# ── End to end against a real server ────────────────────────────────────────


@pytest.mark.parametrize(
    "failure",
    [httpx2.ReadError("connection reset"), httpx2.ConnectTimeout("connect timed out")],
    ids=["read_error", "connect_timeout"],
)
async def test_connection_failure_does_not_poison_later_calls(
    failure: Exception, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One failed tools/call POST kills fastmcp's session; the next call still works."""
    mcp = FastMCP("t")

    @mcp.tool
    async def ping(n: int) -> str:
        return f"pong {n}"

    armed = False
    send = httpx2.AsyncClient.send

    async def flaky_send(self: httpx2.AsyncClient, request: httpx2.Request, **kw: Any) -> Any:
        nonlocal armed
        if armed and b"tools/call" in request.content:
            armed = False
            raise failure
        return await send(self, request, **kw)

    monkeypatch.setattr(httpx2.AsyncClient, "send", flaky_send)
    sock, port = loopback_socket()
    async with (
        running_mcp_server(mcp, sock),
        MCPClient(f"http://127.0.0.1:{port}/mcp", "tok") as client,
    ):
        assert (await client.call_tool("ping", {"n": 1})).text == "pong 1"
        armed = True
        lost = await client.call_tool("ping", {"n": 2})
        recovered = await client.call_tool("ping", {"n": 3})

    assert lost.is_error
    assert "may or may not have run" in lost.text
    assert recovered.text == "pong 3"

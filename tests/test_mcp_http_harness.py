"""Guards the real-HTTP MCP test harness itself (``helpers.running_mcp_server``)."""

import asyncio

from fastmcp import FastMCP
from sse_starlette.sse import AppStatus

from tests.helpers import loopback_socket, mcp_client_roundtrip, running_mcp_server


def _one_tool_server() -> FastMCP:
    mcp: FastMCP = FastMCP("harness-probe")

    @mcp.tool
    def ping() -> str:
        return "pong"

    return mcp


async def _roundtrip(mcp: FastMCP) -> None:
    sock, port = loopback_socket()
    async with running_mcp_server(mcp, sock):
        await mcp_client_roundtrip(port, "unused-token", lambda c: c.list_tools())


async def test_stopping_a_server_leaves_later_servers_usable() -> None:
    """Serving twice in one process must work — see the AppStatus note in ``serving``.

    sse_starlette latches a process-wide "shutting down" flag from whichever
    uvicorn server its watcher can see, and once latched every SSE response
    ends before its body. That turned one server teardown into every later MCP
    roundtrip in the worker hanging until its timeout.
    """
    mcp = _one_tool_server()
    try:
        await _roundtrip(mcp)
        # The watcher polls twice a second; outlast it before judging the flag.
        await asyncio.sleep(1.0)
        assert AppStatus.should_exit is False
        await _roundtrip(mcp)
    finally:
        # Keep a regression here from cascading into every later test.
        AppStatus.should_exit = False

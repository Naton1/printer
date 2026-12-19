"""Serve an ASGI app on a loopback socket inside the running event loop."""

import asyncio
import socket
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Literal

import uvicorn
from sse_starlette.sse import AppStatus
from starlette.types import ASGIApp

_START_TIMEOUT_SECONDS = 30.0
_STOP_TIMEOUT_SECONDS = 5.0


def bind_loopback(port: int = 0) -> socket.socket:
    """A listening socket on 127.0.0.1 at *port*, or at a free port the OS picks."""
    sock = socket.socket()
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        sock.bind(("127.0.0.1", port))
    except OSError:
        sock.close()
        raise
    sock.listen(128)
    sock.setblocking(False)
    return sock


@asynccontextmanager
async def serving(
    app: ASGIApp, sock: socket.socket, *, lifespan: Literal["on", "off"] = "on"
) -> AsyncIterator[None]:
    """Serve *app* on *sock* in this event loop for the block's duration, and
    close the socket after. ``lifespan="off"`` skips the app's own startup.

    Uvicorn gets the bound socket rather than a port: a failed bind inside
    uvicorn is a ``sys.exit(1)`` that tears down the loop instead of raising.
    """
    # sse_starlette latches "shutting down" for the whole process from the first
    # server teardown its watcher sees, after which every SSE response ends before
    # its body; a process that serves one app after another must opt out. Nothing
    # here relies on the drain: callers close their clients before the block ends.
    AppStatus.disable_automatic_graceful_drain()  # type: ignore[no-untyped-call]
    port = sock.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning", lifespan=lifespan))
    task = asyncio.create_task(server.serve(sockets=[sock]))
    deadline = time.monotonic() + _START_TIMEOUT_SECONDS
    while not server.started:
        if task.done():
            await task  # surfaces whatever killed startup
            raise RuntimeError(f"Server exited before startup on port {port}")
        if time.monotonic() >= deadline:
            task.cancel()
            raise TimeoutError(
                f"Server did not start on port {port} within {_START_TIMEOUT_SECONDS}s"
            )
        await asyncio.sleep(0.05)
    try:
        yield
    finally:
        server.should_exit = True
        try:
            await asyncio.wait_for(task, timeout=_STOP_TIMEOUT_SECONDS)
        except TimeoutError:
            task.cancel()
        sock.close()

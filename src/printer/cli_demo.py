"""``printer demo``: the dashboard over synthetic sessions, with no keys and nothing
that can trade."""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

from printer.support.paths import DEMO_DIR

console = Console()


def demo(
    port: Annotated[
        int, typer.Option("--port", "-p", help="Port to serve on; 0 picks a free one")
    ] = 0,
    directory: Annotated[
        Path, typer.Option("--dir", help="Where the demo keeps its data")
    ] = DEMO_DIR,
    reset: Annotated[
        bool, typer.Option("--reset", help="Replace the demo's data with a fresh seed")
    ] = False,
) -> None:
    """Open the dashboard over a few weeks of synthetic sessions.

    No broker keys, no model sign-in, and nothing in it can trade. The first run
    seeds the data; later runs reuse it.
    """
    import uvicorn

    from printer.dashboard.web import HTTP_DRAIN_SECONDS
    from printer.demo.server import DemoFiles, DemoRefusedError, create_demo_app
    from printer.mcp.serve import bind_loopback

    files = DemoFiles(directory.expanduser())
    # Seeding logs each row it writes and each risk verdict of the story's orders as
    # live; the demo's own Logs page shows the story's log.
    logging.getLogger().setLevel(logging.ERROR)
    try:
        seeded = asyncio.run(
            files.prepare(
                datetime.now(UTC),
                reset=reset,
                seeding=lambda: console.print("Seeding the demo data..."),
            )
        )
    except DemoRefusedError as exc:
        console.print(f"[red]Error:[/red] {exc}.", soft_wrap=True)
        raise typer.Exit(1) from None
    except OSError as exc:
        console.print(
            f"[red]Error:[/red] Can't write the demo data in {files.root}: {exc.strerror or exc}.",
            soft_wrap=True,
        )
        raise typer.Exit(1) from None
    if not seeded:
        when = datetime.fromtimestamp(files.marks.stat().st_mtime, UTC)
        console.print(
            f"Reusing the demo data seeded {when:%Y-%m-%d %H:%M} UTC; --reset seeds it afresh."
        )
    logging.getLogger().setLevel(logging.WARNING)
    try:
        sock = bind_loopback(port)
    except OSError as exc:
        console.print(f"[red]Error:[/red] Can't serve on 127.0.0.1:{port}: {exc.strerror}.")
        raise typer.Exit(1) from None
    port = sock.getsockname()[1]
    app = create_demo_app(files, port=port)
    console.print(
        f"[bold]Printer demo at http://127.0.0.1:{port}[/bold]: synthetic sessions, "
        "nothing here trades."
    )
    console.print(
        f"Ctrl+C stops it. Delete the demo data with: rm -rf {files.root}", soft_wrap=True
    )
    config = uvicorn.Config(
        app,
        log_level="warning",
        log_config=None,
        access_log=False,
        timeout_graceful_shutdown=HTTP_DRAIN_SECONDS,
    )
    uvicorn.Server(config).run(sockets=[sock])

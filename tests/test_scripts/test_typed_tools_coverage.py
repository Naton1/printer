"""Drift check — fail if a new MCP tool is registered but typed_tools.py is stale.

mypy already catches signature/return-type drift in tools that already have a
wrapper. The remaining gap is: a tool gets added to a ``*_TOOLS`` tuple but no
caller uses it yet, so the wrapper is silently missing until someone runs
``uv run s gen_mcp_client``. This test closes that gap.
"""

from __future__ import annotations

import pytest
from fastmcp import FastMCP
from pydantic import SecretStr

from printer.config import Settings
from printer.mcp.run_context import RunContextRegistry
from printer.mcp.server import register_all_tools
from printer.scripted.typed_tools import TypedTools


@pytest.mark.asyncio
async def test_typed_tools_covers_every_registered_tool() -> None:
    settings = Settings(
        fmp_api_key=SecretStr("test-key"),
        reddit_client_id=SecretStr("test-key"),
        reddit_client_secret=SecretStr("test-key"),
        semantic_scholar_api_key=SecretStr("test-key"),
    )
    server = FastMCP(name="coverage-check")
    register_all_tools(server, settings, RunContextRegistry())
    registered = {t.name for t in await server.list_tools()}

    methods = {n for n in vars(TypedTools) if not n.startswith("_") and not n.startswith("try_")}

    missing = registered - methods
    extra = methods - registered
    assert not missing and not extra, (
        f"typed_tools.py is stale — run `uv run s gen_mcp_client`. "
        f"missing={sorted(missing)} extra={sorted(extra)}"
    )

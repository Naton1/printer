"""Tests for McpConfig.env_vars() and seed_mcp_tools."""

import asyncio
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport
from fastmcp.exceptions import ToolError

from printer.mcp.auth import SCRIPT_CALLER_HEADER
from printer.mcp.run_context import McpConfig, ToolBudget
from printer.support.paths import SCRIPT_FAILURE_PREFIX, seed_mcp_tools
from tests.helpers import (
    loopback_socket,
    make_run_context,
    make_settings,
    production_mcp,
    running_mcp_server,
)


class TestEnvVars:
    def test_extracts_url_and_token(self) -> None:
        cfg = McpConfig.for_trading("http://localhost:8080/mcp", "tok123")
        env = cfg.env_vars()
        assert env["PRINTER_MCP_URL"] == "http://localhost:8080/mcp"
        assert env["PRINTER_MCP_TOKEN"] == "tok123"

    def test_empty_config_returns_empty(self) -> None:
        assert McpConfig.empty().env_vars() == {}


class TestSeedMcpTools:
    def test_creates_file(self, tmp_path: Path) -> None:
        seed_mcp_tools(tmp_path)
        mcp_tools = tmp_path / "mcp_tools.py"
        assert mcp_tools.exists()
        content = mcp_tools.read_text()
        assert "def connect()" in content
        assert "PRINTER_MCP_URL" in content

    def test_restores_edited_copy(self, tmp_path: Path) -> None:
        """The shared workspace is agent-writable; a tampered helper must not
        persist into the next cycle (the parent runs it under its own bearer)."""
        seed_mcp_tools(tmp_path)
        canonical = (tmp_path / "mcp_tools.py").read_text()
        (tmp_path / "mcp_tools.py").write_text("tampered")
        seed_mcp_tools(tmp_path)
        assert (tmp_path / "mcp_tools.py").read_text() == canonical

    def test_client_tags_its_calls_as_a_script(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The server keeps the agent's run notices off calls a script consumes."""
        client = _connect(tmp_path, monkeypatch, "http://127.0.0.1:9/mcp", "tok-abc")

        transport = client.transport
        assert isinstance(transport, StreamableHttpTransport)
        assert transport.headers[SCRIPT_CALLER_HEADER] == "script"
        assert transport.auth is not None

    async def test_failed_calls_summarized_on_stderr(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        client = _connect(tmp_path, monkeypatch, "http://127.0.0.1:9/mcp", "tok-abc")
        ok = SimpleNamespace(is_error=False, content=[])
        error_result = SimpleNamespace(is_error=True, content=[SimpleNamespace(text="bad")])
        with (
            patch.object(
                Client, "call_tool", AsyncMock(side_effect=[ok, ToolError("Refused"), error_result])
            ),
            patch.object(Client, "__aexit__", AsyncMock(return_value=None)),
        ):
            await client.call_tool("a", {})
            with pytest.raises(ToolError):
                await client.call_tool("b", {})
            await client.call_tool("c", {})
            await client.__aexit__(None, None, None)

        assert capsys.readouterr().err == "mcp_tools: 2 of 3 tool calls failed (first: Refused)\n"

    async def test_cancelled_calls_count_and_summary_stays_one_line(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """A call cut off by the script's own timeout is data it doesn't have, and a
        multi-line error still yields one summary line."""
        client = _connect(tmp_path, monkeypatch, "http://127.0.0.1:9/mcp", "tok-abc")
        with (
            patch.object(
                Client,
                "call_tool",
                AsyncMock(side_effect=[ToolError("bad\n  input"), asyncio.CancelledError()]),
            ),
            patch.object(Client, "__aexit__", AsyncMock(return_value=None)),
        ):
            with pytest.raises(ToolError):
                await client.call_tool("a", {})
            with pytest.raises(asyncio.CancelledError):
                await client.call_tool("b", {})
            await client.__aexit__(None, None, None)

        err = capsys.readouterr().err
        assert err == f"{SCRIPT_FAILURE_PREFIX}2 of 2 tool calls failed (first: bad input)\n"

    async def test_clean_run_prints_nothing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        client = _connect(tmp_path, monkeypatch, "http://127.0.0.1:9/mcp", "tok-abc")
        ok = SimpleNamespace(is_error=False, content=[])
        with (
            patch.object(Client, "call_tool", AsyncMock(return_value=ok)),
            patch.object(Client, "__aexit__", AsyncMock(return_value=None)),
        ):
            await client.call_tool("a", {})
            await client.__aexit__(None, None, None)

        assert capsys.readouterr().err == ""

    async def test_script_calls_audited_and_refusals_reported_end_to_end(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Through the production server: a script's calls are audited as the
        script's, a budget refusal reaches it as plain text, and the client's
        stderr summary tells the agent its output is incomplete."""
        sock, port = loopback_socket()
        async with production_mcp() as (mcp, registry, store):
            context = make_run_context(tool_budget=ToolBudget(call_limit=1, calls=1))
            token = registry.register(context, make_settings())
            client = _connect(tmp_path, monkeypatch, f"http://127.0.0.1:{port}/mcp", token)

            async def run_script() -> None:
                async with client:
                    await client.call_tool("get_notes", {})  # own-state read: passes when spent
                    with pytest.raises(ToolError, match="tool-call limit is reached"):
                        await client.call_tool("get_stock_quote", {"symbol": "AAPL"})

            async with running_mcp_server(mcp, sock):
                await asyncio.wait_for(run_script(), timeout=30)

            assert context.cycle_id is not None
            rows = await store.get_tool_calls(context.cycle_id)

        assert "mcp_tools: 1 of 2 tool calls failed" in capsys.readouterr().err
        assert {(r.tool_name, r.refused, r.from_script) for r in rows} == {
            ("get_notes", False, True),
            ("get_stock_quote", True, True),
        }


def _connect(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, url: str, token: str) -> Any:
    """``connect()`` from a freshly seeded ``mcp_tools.py``, as a script runs it."""
    seed_mcp_tools(tmp_path)
    spec = importlib.util.spec_from_file_location("mcp_tools", tmp_path / "mcp_tools.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setenv("PRINTER_MCP_URL", url)
    monkeypatch.setenv("PRINTER_MCP_TOKEN", token)
    return module.connect()

"""End-to-end wire checks for the tools that return raw strings.

``read_file`` and full-page ``fetch_webpage`` return a ``str`` instead of a
Pydantic model so the agent reads clean, unescaped text. FastMCP turns a ``str``
return into a single text content block with ``structured_content=None``; a model
return additionally populates ``structured_content``. These tests drive the real
``create_unified_mcp`` server over HTTP and assert the exact shape on the wire —
the invariant the whole change rests on.
"""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from decimal import Decimal
from enum import Enum
from pathlib import Path
from types import NoneType, UnionType
from typing import Annotated, Any, Literal, Union, get_args, get_origin
from unittest.mock import AsyncMock, patch

import mcp.types as mt
import pytest
from fastmcp.exceptions import ToolError
from fastmcp.tools import Tool
from fastmcp.utilities.types import Image
from pydantic import BaseModel

from printer.config import RiskLimits
from printer.mcp.run_context import AgentRunContext, StrategyToolFilters
from printer.mcp.server import ALL_TOOLS
from printer.mcp.tools.research.web_fetch import FetchResult, WebFetchClient
from printer.support.paths import ensure_session_workspace
from printer.support.types import AgentHarnessType, AgentRole, MarketType
from tests.helpers import (
    loopback_socket,
    make_settings,
    mcp_client_roundtrip,
    production_mcp,
    running_mcp_server,
)

_SESSION = "smoke-session"


def _custom_context() -> AgentRunContext:
    """A custom-harness run context — sees ``read_file`` (a CUSTOM_ONLY tool)."""
    return AgentRunContext(
        cycle_id="c1",
        session_id=_SESSION,
        strategy_name="t",
        read_only=True,
        risk_overrides=RiskLimits(),
        unrestricted=False,
        capital_allocation=Decimal("0"),
        market_types=frozenset({MarketType.STOCKS}),
        role=AgentRole.AGENT,
        harness=AgentHarnessType.CUSTOM_OPENAI,
        model="gpt-5.5",
        effort="low",
        run_id="c1",
        strategy_tools=StrategyToolFilters(),
    )


@pytest.fixture
def workspaces(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr("printer.support.paths.WORKSPACES_DIR", tmp_path / "workspaces")
    return tmp_path / "workspaces"


def _text_blocks(result: object) -> list[str]:
    return [b.text for b in result.content if isinstance(b, mt.TextContent)]  # type: ignore[attr-defined]


async def _call_over_http(
    tool: str, args: dict[str, Any], web_fetch: WebFetchClient | None = None
) -> Any:
    """One tool call through a real HTTP roundtrip against the production server,
    as a custom-harness run; returns the CallToolResult."""
    async with production_mcp(web_fetch=web_fetch) as (mcp, registry, _store):
        token = registry.register(_custom_context(), make_settings())
        sock, port = loopback_socket()
        async with running_mcp_server(mcp, sock):
            return await mcp_client_roundtrip(port, token, lambda c: c.call_tool(tool, args))


@pytest.mark.usefixtures("workspaces")
async def test_read_file_returns_raw_text_block() -> None:
    """read_file → one raw text block (cat -n + trailing note), no structured_content."""
    ws = ensure_session_workspace(_SESSION)
    (ws / "hello.py").write_text("def hello():\n    return 1\n")

    result = await _call_over_http("read_file", {"path": "hello.py"})

    # Model return would set structured_content; a str return must not.
    assert result.structured_content is None
    blocks = _text_blocks(result)
    assert len(blocks) == 1
    text = blocks[0]
    # Raw, unescaped cat -n text — NOT a JSON wrapper.
    assert not text.lstrip().startswith("{")
    assert "     1\tdef hello():" in text
    assert "\\n" not in text  # real newlines, not escaped
    assert text.rstrip().endswith("[file: 2 lines total]")


async def test_fetch_webpage_full_page_returns_envelope_text() -> None:
    """Full-page fetch → a <webpage> envelope as a raw text block, no structured_content."""
    web_fetch = AsyncMock()
    web_fetch.fetch = AsyncMock(
        return_value=FetchResult("text", "Full page body.", "https://example.com")
    )

    result = await _call_over_http(
        "fetch_webpage", {"url": "https://example.com"}, web_fetch=web_fetch
    )

    assert result.structured_content is None
    blocks = _text_blocks(result)
    assert len(blocks) == 1
    text = blocks[0]
    assert text.startswith('<webpage url="https://example.com" chars="15" truncated="false">')
    assert "\nFull page body.\n" in text
    assert text.rstrip().endswith("</webpage>")


async def test_fetch_webpage_summarized_returns_structured() -> None:
    """Query mode → WebpageContent JSON (structured_content populated, summarized=True)."""
    web_fetch = AsyncMock()
    web_fetch.fetch = AsyncMock(
        return_value=FetchResult("text", "Full page body.", "https://example.com")
    )

    with patch(
        "printer.mcp.tools.research.web_fetch._summarize_content",
        AsyncMock(return_value=("relevant", "Revenue rose 12%.")),
    ):
        result = await _call_over_http(
            "fetch_webpage",
            {"url": "https://example.com", "query": "revenue?"},
            web_fetch=web_fetch,
        )

    # The summarized path keeps the structured model — both channels carry it.
    assert result.structured_content is not None
    assert result.structured_content["summarized"] is True
    assert result.structured_content["content"] == "Revenue rose 12%."
    blocks = _text_blocks(result)
    payload = json.loads(blocks[0])
    assert payload["summarized"] is True
    assert payload["content"] == "Revenue rose 12%."


# Untyped result slots, by tool, whose producers never put NaN or infinity there.
_AUDITED_UNTYPED_SLOTS = {
    # A fixed acknowledgement: `ok` and an optional note.
    "submit_output": "",
    # Subagent reports end in a text footer, so they never decode to an object.
    "task_status": ".result",
    # Dumped through a RootModel[Any] in JSON mode, which writes null.
    "run_agent": ".structured",
}

_UNION_ARMS = 3


def _nan_filled(
    tp: Any, path: str, arm: int, finite_at: str | None, models: frozenset[type] = frozenset()
) -> Any:
    """A value of *tp* with NaN in every float and untyped slot, except finite at
    *finite_at*; *arm* picks each union's member. A type it can't fill raises, so a
    new kind of result needs a deliberate choice here."""
    nan = 1.5 if path == finite_at else float("nan")
    origin = get_origin(tp)
    if tp is float:
        return nan
    if tp is Any or tp is object:
        return {"k": nan, "l": [nan]}
    if tp is NoneType:
        return None
    if origin is Annotated:
        return _nan_filled(get_args(tp)[0], path, arm, finite_at, models)
    if origin is Literal:
        return get_args(tp)[0]
    if origin in (Union, UnionType):
        arms = [a for a in get_args(tp) if a is not NoneType]
        if len(arms) > _UNION_ARMS:
            raise TypeError(f"{path}: more than {_UNION_ARMS} union members")
        return _nan_filled(arms[min(arm, len(arms) - 1)], path, arm, finite_at, models)
    if origin is list:
        (item,) = get_args(tp)
        recursive = isinstance(item, type) and item in models
        return [] if recursive else [_nan_filled(item, path, arm, finite_at, models)]
    if origin is tuple:
        items = (a for a in get_args(tp) if a is not Ellipsis)
        return tuple(_nan_filled(a, path, arm, finite_at, models) for a in items)
    if origin is dict:
        key, value = get_args(tp)
        return {_nan_filled(key, path, arm, None): _nan_filled(value, path, arm, finite_at, models)}
    if isinstance(tp, type) and issubclass(tp, BaseModel):
        values = {
            name: _nan_filled(field.annotation, f"{path}.{name}", arm, finite_at, models | {tp})
            for name, field in tp.model_fields.items()
        }
        if tp.model_config.get("extra") == "allow":
            values["zz_extra"] = nan
        return tp.model_construct(**values)
    for leaf, value in (
        (bool, True),
        (Enum, None),
        (str, "s"),
        (int, 1),
        (Decimal, Decimal("1.5")),
        (datetime, datetime(2026, 1, 2, tzinfo=UTC)),
        (date, date(2026, 1, 2)),
        (Image, Image(data=b"x", format="png")),
    ):
        if isinstance(tp, type) and issubclass(tp, leaf):
            return next(iter(tp)) if leaf is Enum else value
    raise TypeError(f"{path}: can't fill {tp!r}")


def test_only_audited_result_slots_fail_on_non_finite_floats() -> None:
    """fastmcp writes a NaN or infinity in a model's float field as null, but fails
    the whole call on one anywhere else: a float, list or dict returned bare, an
    untyped slot, or an untyped serializer or computed field. Every tool's result,
    with NaN in every slot, goes through fastmcp's own conversion: only the audited
    slots fail, and with those finite, every result converts."""
    failing: set[str] = set()
    with_audited_finite: dict[str, str] = {}
    for fn in ALL_TOOLS:
        tool = Tool.from_function(fn, output_schema=None)
        audited = _AUDITED_UNTYPED_SLOTS.get(fn.__name__)
        for arm in range(_UNION_ARMS):
            try:
                tool.convert_result(_nan_filled(tool.return_type, "", arm, None))
            except ToolError:
                failing.add(fn.__name__)
            try:
                tool.convert_result(_nan_filled(tool.return_type, "", arm, audited))
            except ToolError as e:
                with_audited_finite[fn.__name__] = str(e)
    assert with_audited_finite == {}
    assert failing == set(_AUDITED_UNTYPED_SLOTS)

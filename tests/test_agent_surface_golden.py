"""Snapshot suite for what the agents see: prompts, tool descriptions, schemas.

Any agent-visible change shows up here as a diff with its size. Regenerate with
``uv run pytest tests/test_agent_surface_golden.py --update-goldens`` and review
the golden diff like code. Each test owns one golden directory, so a snapshot
nothing produces anymore fails the suite (and is deleted on regeneration).
Per-strategy snapshots cover the bundled strategies, under strategies/examples
and strategies/_test.
"""

import asyncio
import json
from collections.abc import Iterator, Mapping
from compression import zstd
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import BaseModel, SecretStr

from printer.agents.subagents import SUBAGENTS
from printer.agents.subagents.effective import get_effective_subagents
from printer.config import OPENAI_API_BASE_URL
from printer.core.strategy import load_strategy
from printer.harnesses.claude_agent_sdk import ClaudeAgentSdkHarness
from printer.harnesses.custom import synthetics
from printer.harnesses.custom.harness import CustomHarness
from printer.harnesses.custom.openai_auth import ApiKeyAuth, ChatGPTPlanAuth, OpenAIAuth
from printer.harnesses.custom.openai_provider import OpenAIResponsesProvider
from printer.harnesses.custom.openai_record import AuthFiles, save_record
from printer.harnesses.custom.types import (
    ImageChunk,
    Message,
    ServerToolBlock,
    TextBlock,
    TextChunk,
    ThinkingBlock,
    ToolResultBlock,
    ToolSchema,
    ToolUseBlock,
)
from printer.harnesses.models import CycleReport
from printer.prompts.builder import build_cycle_prompt
from printer.support.types import AgentHarnessType, AgentRole
from printer.tracking.store import TrackingStore
from tests.agent_fakes import FakeOpenAIAuth, make_sign_in_record
from tests.cycle_fixtures import CYCLE_FIXTURES, NOW, SESSION_ID
from tests.golden_suite import (
    bound_role_context,
    check_golden_dir,
    dedupe,
    delegate_sections,
    delegate_tool_sets,
    full_surface_settings,
    main_agent_tools,
    spawn_subagent_tools,
    strategies,
    system_prompts,
    tool_json,
    tool_set,
)
from tests.helpers import make_populated_registry, make_settings, prompt_clock
from tests.role_fixtures import STRATEGY as ROLE_STRATEGY
from tests.role_fixtures import build_role_session


@pytest.fixture
def pinned_clock() -> Iterator[None]:
    with prompt_clock(NOW):
        yield


# ── Cycle prompt ─────────────────────────────────────────────────────────────


@pytest.mark.usefixtures("pinned_clock")
def test_cycle_prompts(request: pytest.FixtureRequest) -> None:
    files = {}
    for make_fixture in CYCLE_FIXTURES:
        fixture = make_fixture()
        files[f"{fixture.name}.txt"] = build_cycle_prompt(
            fixture.performance_context, live=fixture.live, **fixture.kwargs
        )
    check_golden_dir(request, "cycle", files)


# ── System prompt per strategy ───────────────────────────────────────────────


def test_system_prompts(request: pytest.FixtureRequest) -> None:
    settings = full_surface_settings()
    prompts = system_prompts(strategies(settings), settings)
    check_golden_dir(request, "system", dedupe(prompts, ".txt"))


def test_harness_added_text(request: pytest.FixtureRequest, tmp_path: Path) -> None:
    """What each harness adds to the system prompt, the custom harness's own tools,
    and its requests on each route."""
    harnesses: dict[str, type[ClaudeAgentSdkHarness | CustomHarness]] = {
        "claude_agent_sdk": ClaudeAgentSdkHarness,
        "custom_openai": CustomHarness,
    }
    files = {
        f"submit_output_{name}.txt": harness.structured_system_prompt(CycleReport, "<system rules>")
        for name, harness in harnesses.items()
    }
    files["custom_openai_message_subagent.json"] = tool_json(synthetics.message_subagent_tool())
    files["custom_openai_request.json"] = asyncio.run(_custom_openai_requests(_plan(tmp_path)))
    files["custom_openai_request_api_key.json"] = asyncio.run(
        _custom_openai_requests(
            ApiKeyAuth(
                SecretStr("<token>"),
                base_url=OPENAI_API_BASE_URL,
                web_search=True,
                user_agent=_USER_AGENT,
            )
        )
    )
    check_golden_dir(request, "harness", files)

    settings = full_surface_settings()
    spawn_tools = spawn_subagent_tools(strategies(settings), settings)
    check_golden_dir(request, "custom_openai_spawn_subagent", dedupe(spawn_tools, ".json"))


# What the custom provider sends for a fixed conversation: an agent turn replaying
# every block kind, a one-shot completion, and a compaction summary.
_REQUEST_TOOLS = [
    ToolSchema(
        name="get_quote",
        description="Latest quote for a ticker.",
        input_schema={
            "type": "object",
            "properties": {"symbol": {"type": "string"}},
            "required": ["symbol"],
            "additionalProperties": False,
        },
    ),
    ToolSchema(
        name="save_note",
        description="Save a note.",
        input_schema={"type": "object", "properties": {"text": {"type": "string"}}},
    ),
]
_REQUEST_MESSAGES = [
    Message(role="user", content=[TextBlock(text="Check SPY and today's news.")]),
    Message(
        role="assistant",
        content=[
            ThinkingBlock(thinking="Quote first, then the news.", encrypted_content="enc-1"),
            ServerToolBlock(
                raw={
                    "type": "web_search_call",
                    "id": "ws_1",
                    "status": "completed",
                    "action": {"type": "search", "query": "SPY news"},
                }
            ),
            TextBlock(text="Checking the quote.", phase="commentary"),
            ToolUseBlock(id="call_1", name="get_quote", input={"symbol": "SPY"}),
        ],
    ),
    Message(role="user", content=[ToolResultBlock(tool_use_id="call_1", content='{"last": 601}')]),
    Message(
        role="assistant",
        content=[ToolUseBlock(id="call_2", name="save_note", input={"text": "SPY 601"})],
    ),
    Message(
        role="user",
        content=[
            ToolResultBlock(
                tool_use_id="call_2",
                content=[TextChunk(text="saved"), ImageChunk(media_type="image/png", data="iVBO")],
            ),
            TextBlock(text="Continue."),
        ],
    ),
]
_SSE_COMPLETED = (
    b'data: {"type":"response.completed","response":{"status":"completed",'
    b'"usage":{"input_tokens":1,"output_tokens":1}}}\n\n'
)
# Headers httpx adds on its own.
_TRANSPORT_HEADERS = frozenset({"host", "accept-encoding", "connection", "content-length"})


def _request_record(name: str, request: httpx.Request) -> dict[str, Any]:
    raw = request.content
    if request.headers.get("content-encoding") == "zstd":
        raw = zstd.decompress(raw)
    body = json.loads(raw)
    headers = {k: v for k, v in request.headers.items() if k not in _TRANSPORT_HEADERS}
    record = json.dumps({"name": name, "url": str(request.url), "headers": headers, "body": body})
    if key := body.get("prompt_cache_key"):
        record = record.replace(key, "<cache-key>")
    return dict(json.loads(record))


_USER_AGENT = "printer/<build>"


def _plan(tmp_path: Path) -> ChatGPTPlanAuth:
    """A ChatGPT plan sign-in whose access token is ``<token>``, valid for decades."""
    files = AuthFiles(tmp_path / "auth")
    record = make_sign_in_record(files, access_token="<token>", expires_at=4_102_444_800.0)
    save_record(files, record)
    return ChatGPTPlanAuth(files, web_search=True, user_agent=_USER_AGENT)


async def _custom_openai_requests(auth: OpenAIAuth) -> str:
    sent: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(
            200, content=_SSE_COMPLETED, headers={"content-type": "text/event-stream"}
        )

    provider = OpenAIResponsesProvider("gpt-6.2-sol", "max", auth=auth)
    provider._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        agent = provider.prepare(system="<system prompt>", tools=_REQUEST_TOOLS)
        async for _ in provider.stream(template=agent, messages=_REQUEST_MESSAGES):
            pass
        one_shot = provider.prepare(system="", tools=[], native_tools=False)
        page = [Message(role="user", content=[TextBlock(text="Summarize this page.")])]
        async for _ in provider.stream(template=one_shot, messages=page):
            pass
        await provider.summarize(system="<compaction prompt>", user_text="<transcript>")
    finally:
        await provider.aclose()
        await auth.aclose()
    names = ("agent_turn", "completion", "compaction_summary")
    records = [_request_record(name, req) for name, req in zip(names, sent, strict=True)]
    return json.dumps(records, indent=2, sort_keys=True) + "\n"


# ── Role prompts ─────────────────────────────────────────────────────────────


def test_role_system_prompts(request: pytest.FixtureRequest) -> None:
    from printer.agents.background import ops_monitor
    from printer.agents.sleep import dreamer, light_dream, optimizer, watcher
    from printer.mcp.tools.meta import advisor

    prompts = {
        # Confined, as in the container; the live schema changes with every migration.
        "ops_monitor": ops_monitor.render_system_prompt("<database schema>", confined=True),
        "light_dream": light_dream._LIGHT_DREAM_SYSTEM_PROMPT,
        "dreamer": dreamer._dreamer_system_prompt(running_memory=True),
        "dream_screen": dreamer._DREAM_SCREEN_PROMPT,
        "watcher": watcher._WATCHER_SYSTEM_PROMPT,
        "optimizer": optimizer._OPTIMIZER_SYSTEM_PROMPT,
        "advisor": advisor._ADVISOR_SYSTEM_PROMPT,
    }
    check_golden_dir(request, "roles", {f"{name}.txt": p for name, p in prompts.items()})


def test_role_output_schemas(request: pytest.FixtureRequest) -> None:
    """The report schema each role run submits; the main agent's is in the tool catalog."""
    from printer.agents.background.ops_monitor import OpsReport
    from printer.agents.sleep.dreamer import DreamReport, DreamScreen
    from printer.agents.sleep.light_dream import LightDreamResult
    from printer.agents.sleep.numeric_triggers import OptimizedWatcher
    from printer.agents.sleep.watcher_spec import WatcherCheckResult
    from printer.mcp.tools.meta.advisor import AdvisorVerdict

    models: dict[str, type[BaseModel]] = {
        "watcher": WatcherCheckResult,
        "optimizer": OptimizedWatcher,
        "advisor": AdvisorVerdict,
        "dream_screen": DreamScreen,
        "dreamer": DreamReport,
        "light_dream": LightDreamResult,
        "ops_monitor": OpsReport,
    }
    files = {
        f"{name}.json": json.dumps(model.model_json_schema(), indent=2, sort_keys=True) + "\n"
        for name, model in models.items()
    }
    check_golden_dir(request, "role_outputs", files)


async def test_role_user_prompts(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each role's user prompt, gathered from a fixture session at a fixed instant."""
    from printer.agents.sleep import optimizer
    from printer.agents.sleep.dreamer import gather_review
    from printer.agents.sleep.light_dream import (
        CycleCapture,
        _build_user_prompt,
        gather_light_dream,
    )

    db = tmp_path / "session.db"
    cycle_id = await build_role_session(db, monkeypatch)
    settings = make_settings()
    strategy = load_strategy(ROLE_STRATEGY, trading_mode=settings.trading_mode)
    async with await TrackingStore.create(db_path=db) as store:
        review = await gather_review(store, SESSION_ID, cycle_id, now=NOW)
        light_dream = await gather_light_dream(store, SESSION_ID, strategy, settings, now=NOW)
        watcher = await optimizer.gather_optimizer(store, SESSION_ID)
    assert review is not None and light_dream is not None and watcher is not None
    files = {
        "dream_screen.txt": review.screen_prompt(strategy.strategy),
        "dreamer.txt": review.review_prompt(
            strategy.strategy, "Four cycles since the last review.", now=NOW
        ),
        "light_dream.txt": light_dream.user_prompt,
        # A run catching up on a backlog the session has moved past.
        "light_dream_catch_up.txt": _build_user_prompt(
            cycles=[
                CycleCapture(4, "Sold KO.", "Rebuy KO.", reasoning="[seq 0]\nKO fills at the bid."),
                CycleCapture(5, "Held.", "Wait for CPI."),
            ],
            strategy_text=strategy.strategy,
            current_memory="Existing memory.",
            now=NOW,
            latest_cycle=7,
        ),
        "optimizer.txt": optimizer._format_user_prompt(watcher),
    }
    check_golden_dir(request, "role_inputs", files)


def test_subagent_specs(request: pytest.FixtureRequest) -> None:
    files = {}
    for spec in SUBAGENTS:
        header = {
            "description": spec.description,
            "markets": sorted(spec.markets),
            "roles": sorted(spec.roles),
            "only_these_tools": list(spec.only_these_tools),
            "inherit_parent_tools": spec.inherit_parent_tools,
        }
        files[f"{spec.name}.txt"] = f"{json.dumps(header, indent=2)}\n\n{spec.prompt}"
    check_golden_dir(request, "subagents", files)


async def test_light_dream_off(
    request: pytest.FixtureRequest, tracking_store: TrackingStore
) -> None:
    """With the light dream off, no prompt describes a running memory and no role is
    handed the tool that reads it: the agent's system rules, the deep dreamer and its
    validator are pinned, and every delegate loses exactly that tool."""
    from printer.agents.sleep import dreamer

    on = full_surface_settings()
    off = on.model_copy(update={"light_dream_enabled": False})
    strategy = load_strategy("example-stock-trader", trading_mode=off.trading_mode)
    validator = next(
        s
        for s in get_effective_subagents(off, strategy, role=AgentRole.DREAMER)
        if s.name == "dream_validator"
    )
    files = {
        "system_rules.txt": system_prompts([strategy], off)[strategy.name],
        "dreamer.txt": dreamer._dreamer_system_prompt(running_memory=False),
        "dream_validator.txt": validator.prompt,
    }
    check_golden_dir(request, "light_dream_off", files)

    bundled = strategies(on)
    on_registry = await make_populated_registry(settings=on, store=tracking_store)
    off_registry = await make_populated_registry(settings=off, store=tracking_store)
    sets_on = delegate_tool_sets(bundled, on_registry, on)
    sets_off = delegate_tool_sets(bundled, off_registry, off)
    stripped = {
        name: "\n".join(t for t in tools.split("\n") if t != "get_running_memory")
        for name, tools in sets_on.items()
    }
    assert sets_on != stripped
    assert sets_off == stripped


# ── Tool surface ─────────────────────────────────────────────────────────────


def _tool_catalog(surfaces: Mapping[str, Mapping[str, dict[str, Any]]]) -> dict[str, Any]:
    """Every tool once, keyed by name; a strategy that sees a tool differently from
    the first strategy that saw it adds a ``name [strategy]`` entry."""
    catalog: dict[str, Any] = {}
    for strategy_name, tools in surfaces.items():
        for name, entry in tools.items():
            key = name if catalog.get(name, entry) == entry else f"{name} [{strategy_name}]"
            catalog.setdefault(key, entry)
    return catalog


async def test_main_agent_tool_surface(
    request: pytest.FixtureRequest, tracking_store: TrackingStore
) -> None:
    """Each tool's description + schema as the main agent receives it on tools/list,
    and which tool set each strategy's agent sees."""
    settings = full_surface_settings()
    surfaces = await main_agent_tools(strategies(settings), settings, tracking_store)
    catalog = json.dumps(_tool_catalog(surfaces), indent=2, sort_keys=True) + "\n"
    check_golden_dir(request, "tools", {"catalog.json": catalog})
    visible = {name: tool_set(tools) for name, tools in surfaces.items()}
    check_golden_dir(request, "tool_sets", dedupe(visible, ".txt"))


async def test_delegate_tool_sets(
    request: pytest.FixtureRequest, tracking_store: TrackingStore
) -> None:
    """Which tools each role's subagents can call, per strategy: the main agent's
    and the deep dreamer's, plus the ops monitor's on each harness it signs in to."""
    from printer.agents.background.ops_monitor import (
        OpsReport,
        _create_ops_harness,
        ops_run_context,
    )

    settings = full_surface_settings()
    registry = await make_populated_registry(settings=settings, store=tracking_store)
    sets = delegate_tool_sets(strategies(settings), registry, settings)
    files = dedupe(sets, ".txt")
    ops_files = {
        # An instance signed in to Claude.
        "_ops_monitor.txt": AgentHarnessType.CLAUDE_AGENT_SDK,
        "_ops_monitor_custom_openai.txt": AgentHarnessType.CUSTOM_OPENAI,
    }
    for name, harness in ops_files.items():
        ops = _create_ops_harness(settings, harness, openai_auth=FakeOpenAIAuth())
        files[name] = delegate_sections(
            registry,
            "ops_monitor",
            bound_role_context(ops_run_context(ops, shell=settings.unrestricted), OpsReport),
            get_effective_subagents(settings, role=AgentRole.OPS_MONITOR),
            settings,
        )
    check_golden_dir(request, "delegate_tool_sets", files)

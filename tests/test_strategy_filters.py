"""Each subagent and tool filter, set where an operator sets it (a strategy file or the
environment), on what the strategy's agent gets."""

from pathlib import Path

import pytest

from printer.agents.subagents.effective import get_effective_subagents
from printer.core.cycle import _build_run_context, cycle_budgets
from printer.core.strategy import Strategy, load_strategy
from printer.mcp.run_context import OutputCapture
from printer.support.types import AgentHarnessType
from printer.tracking.store import TrackingStore
from tests.helpers import harness_mock, make_populated_registry, make_settings


def _strategy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    lines: str = "",
    harness: AgentHarnessType = AgentHarnessType.CLAUDE_AGENT_SDK,
) -> Strategy:
    (tmp_path / f"{name}.yml").write_text(
        f"name: {name}\nharness: {harness.value}\nstrategy: Example mandate.\n{lines}"
    )
    monkeypatch.setattr("printer.core.strategy._strategies_dir", lambda: tmp_path)
    return load_strategy(name)


def _subagents(strategy: Strategy) -> set[str]:
    return {s.name for s in get_effective_subagents(make_settings(), strategy)}


def test_only_these_subagents(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    strategy = _strategy(
        tmp_path, monkeypatch, "example-only", "only_these_subagents: [codebase]\n"
    )
    assert _subagents(strategy) == {"codebase"}


@pytest.mark.parametrize(
    ("lines", "env", "keeps_codebase"),
    [
        ("additional_disabled_subagents: [codebase]\n", {}, False),
        ("", {"DISABLED_SUBAGENTS": '["codebase"]'}, False),
        ("", {"DEFAULT_DISABLED_SUBAGENTS": '["codebase"]'}, False),
        (
            "additional_enabled_subagents: [codebase]\n",
            {"DEFAULT_DISABLED_SUBAGENTS": '["codebase"]'},
            True,
        ),
    ],
    ids=["strategy-disables", "instance-disables", "instance-default-off", "strategy-opts-in"],
)
def test_a_subagent_filter_takes_one_out_or_brings_it_back(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    lines: str,
    env: dict[str, str],
    keeps_codebase: bool,
) -> None:
    unfiltered = _subagents(_strategy(tmp_path, monkeypatch, "example-unfiltered"))
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    filtered = _subagents(_strategy(tmp_path, monkeypatch, "example-filtered", lines))
    assert "codebase" in unfiltered
    assert filtered == (unfiltered if keeps_codebase else unfiltered - {"codebase"})


async def _tools(tracking_store: TrackingStore, strategy: Strategy) -> set[str]:
    """The tool list a cycle registers for *strategy*'s agent."""
    settings = make_settings()
    registry = await make_populated_registry(settings=settings, store=tracking_store)
    context = _build_run_context(
        "example-cycle",
        "example-session",
        strategy,
        settings,
        harness_mock(strategy.harness),
        strategy.risk or settings.risk,
        cycle_budgets(strategy, settings),
        output_capture=OutputCapture(),
        has_subagents=True,
    )
    return set(registry.allowed_tools(registry.register(context, settings)))


@pytest.mark.parametrize(
    ("harness", "plumbing"),
    [
        # The report goes through submit_output.
        (AgentHarnessType.CLAUDE_AGENT_SDK, {"submit_output"}),
        # The report has its own channel.
        (AgentHarnessType.CODEX, set()),
        # The report goes through submit_output, and its subagents' results through tasks.
        (AgentHarnessType.CUSTOM_OPENAI, {"submit_output", "task_status", "kill_task"}),
    ],
)
async def test_only_these_tools(
    tracking_store: TrackingStore,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    harness: AgentHarnessType,
    plumbing: set[str],
) -> None:
    """All the agent gets, besides what its harness needs to run."""
    lines = "only_these_tools: [get_stock_quote, save_note]\n"
    strategy = _strategy(tmp_path, monkeypatch, "example-only", lines, harness)
    assert await _tools(tracking_store, strategy) == {"get_stock_quote", "save_note", *plumbing}


async def test_additional_disabled_tools(
    tracking_store: TrackingStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    everything = await _tools(tracking_store, _strategy(tmp_path, monkeypatch, "example-all"))
    lines = "additional_disabled_tools: [fetch_webpage]\n"
    strategy = _strategy(tmp_path, monkeypatch, "example-no-fetch", lines)
    assert "fetch_webpage" in everything
    assert await _tools(tracking_store, strategy) == everything - {"fetch_webpage"}

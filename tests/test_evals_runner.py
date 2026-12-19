"""Experiments: trials run blocked by scenario, each recorded against prod's prompt."""

import asyncio
import functools
import json
import os
import shutil
import sys
from datetime import timedelta
from pathlib import Path
from typing import Any, Literal

import httpx
import pytest

from evals import executors
from evals.checkouts import Checkout
from evals.cli import _trial_state
from evals.executors import (
    SPEC_FILE,
    ClaudeAccess,
    ExecutorFailure,
    IsolatedCompleter,
    ModelAccessError,
    NoModel,
    OpenAIApiKey,
    OpenAIPlan,
    SubprocessExecutor,
    model_access,
)
from evals.runner import (
    EXPERIMENT_FILE,
    PROMPT_FILE,
    RESULTS_FILE,
    Arm,
    Experiment,
    PairedDecision,
    TrialRecord,
    TrialRun,
    against_prod,
    first_difference,
    load_experiment,
    paired_decisions,
    run_experiment,
    trial_dir,
    trial_order,
)
from evals.sandbox import complete as complete_child
from evals.sandbox.access import PLAN_TOKEN_ENV, child_openai_auth
from evals.sandbox.spec import ArmModel, TrialOutput, TrialSpec
from evals.sandbox.trial import run_trial
from evals.scenarios import Bundle, ProdModel, Scenario, sha256
from printer.agents.sleep import dreamer
from printer.config import Settings, sanitize_agent_env
from printer.core.strategy import load_strategy, resolve_strategy_path
from printer.harnesses.base import AgentResult, CompletionResult
from printer.harnesses.custom.openai_auth import ChatGPTPlanAuth, user_agent
from printer.harnesses.custom.openai_provider import OpenAIResponsesProvider
from printer.harnesses.custom.openai_record import AuthFiles, load_record, save_record
from printer.harnesses.custom.types import (
    Message,
    ProviderErrorEvent,
    TextBlock,
    ToolSchema,
)
from printer.support.paths import PROJECT_ROOT
from printer.support.types import AgentHarnessType, AgentRole, TradingMode
from printer.support.utils import format_stored_prompt
from printer.tracking.store import TrackingStore
from tests.agent_fakes import (
    SIGNED_IN_AT,
    TokenEndpoint,
    body_of,
    make_sign_in_record,
    token_response,
)
from tests.cycle_fixtures import NOW, SESSION_ID
from tests.helpers import harness_mock, make_scenario
from tests.role_fixtures import STRATEGY, build_role_session

NOOP = ArmModel(harness=AgentHarnessType.NOOP, model="noop", effort="medium")
CLAUDE = ArmModel(harness=AgentHarnessType.CLAUDE_AGENT_SDK, model="m", effort="low")
GPT = ArmModel(harness=AgentHarnessType.CUSTOM_OPENAI, model="m", effort="low")


class InProcessExecutor:
    """Runs trials on the code this test process imported."""

    async def run(self, spec: TrialSpec, trial_dir: Path) -> TrialOutput | ExecutorFailure:
        (trial_dir / SPEC_FILE).write_text(spec.model_dump_json(indent=1))
        return await run_trial(spec)


def _arm(name: str, own_strategies: Path | None = None) -> Arm:
    return Arm(name=name, source="HEAD", sha=name * 40, model=NOOP, own_strategies=own_strategies)


def _experiment(scenario_ids: list[str], arms: list[Arm], **fields: int) -> Experiment:
    return Experiment(
        id="exp",
        role=AgentRole.DREAMER_SCREEN,
        scenario_ids=scenario_ids,
        arms=arms,
        concurrency=fields.get("concurrency", 1),
        seed=fields.get("seed", 7),
        created_at=NOW,
    )


def test_trials_run_blocked_by_scenario_in_a_seeded_arm_order() -> None:
    arms = [_arm("a"), _arm("b"), _arm("c")]
    experiment = _experiment([f"s{i}" for i in range(6)], arms)

    order = trial_order(experiment)

    assert order == trial_order(experiment)
    blocks = [order[i : i + 3] for i in range(0, len(order), 3)]
    for scenario_id, block in zip(experiment.scenario_ids, blocks, strict=True):
        assert {s for s, _ in block} == {scenario_id}
        assert sorted(a.name for _, a in block) == ["a", "b", "c"]
    # The shuffle differs between blocks, so no arm always goes first.
    assert len({tuple(a.name for _, a in block) for block in blocks}) > 1


def test_first_difference_names_the_line() -> None:
    assert first_difference("a\nb\nc", "a\nb\nc") is None
    assert first_difference("a\nb\nc", "a\nB\nc") == (2, "b", "B")
    assert first_difference("a\nb", "a") == (2, "b", None)


@pytest.fixture
async def bundles(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Bundle]:
    """Two scenarios on the role fixture session: one whose recorded prompt the
    trial's gather reproduces, one whose recorded user half it doesn't."""
    session = tmp_path / "session.db"
    cycle_id = await build_role_session(session, monkeypatch)
    strategies = tmp_path / "strategies"
    strategies.mkdir()
    shutil.copy(resolve_strategy_path(STRATEGY), strategies)
    strategy = load_strategy(STRATEGY, TradingMode.LIVE, strategies_dir=strategies)
    async with await TrackingStore.create(db_path=session) as store:
        await store.set_next_wake_at(SESSION_ID, cycle_id, NOW + timedelta(hours=2))
        review = await dreamer.gather_review(store, SESSION_ID, cycle_id, now=NOW)
    assert review is not None
    user = review.screen_prompt(strategy.strategy)

    found = {}
    for run_id, recorded_user in (("same", user), ("drifted", user + "\n")):
        scenario = make_scenario(
            run_id=run_id,
            session_id=SESSION_ID,
            cycle_id=cycle_id,
            as_of=NOW,
            strategy=STRATEGY,
            user_sha256=sha256(recorded_user),
            system_sha256=sha256(dreamer._DREAM_SCREEN_PROMPT),
        )
        bundle = Bundle(tmp_path / "scenarios" / run_id, scenario)
        bundle.root.mkdir(parents=True)
        shutil.copytree(strategies, bundle.strategies)
        bundle.pack_slice(session)
        bundle.write_manifest()
        found[run_id] = bundle
    return found


async def test_an_experiment_records_every_trial_against_prods_prompt(
    tmp_path: Path, bundles: dict[str, Bundle]
) -> None:
    experiment = _experiment(list(bundles), [_arm("a"), _arm("b")], concurrency=2)
    exp_dir = tmp_path / "experiment"
    seen: list[TrialRecord] = []

    await run_experiment(
        experiment,
        exp_dir,
        {name: Bundle.load(b.root) for name, b in bundles.items()},
        {"a": InProcessExecutor(), "b": InProcessExecutor()},
        seen.append,
    )

    loaded, records = load_experiment(exp_dir)
    assert loaded == experiment and records == seen
    assert json.loads((exp_dir / EXPERIMENT_FILE).read_text())["id"] == "exp"
    assert len((exp_dir / RESULTS_FILE).read_text().splitlines()) == 4
    assert sorted((r.scenario_id, r.arm) for r in records) == sorted(
        (s, a.name) for s, a in trial_order(experiment)
    )
    for record in records:
        # The no-op harness records the re-gathered prompt, then produces no verdict.
        assert isinstance(record.outcome, TrialOutput) and record.outcome.run_id is not None
        assert record.run is not None
        assert record.run.status == "failed" and record.run.result is None
        assert record.run.web_searches == 0
        assert (record.run.input_tokens, record.run.cost_usd) == (None, None)
        assert record.run.system_matches_prod is True
        assert record.run.user_matches_prod is (record.scenario_id == "same")
        directory = trial_dir(exp_dir, record.scenario_id, record.arm)
        assert (directory / PROMPT_FILE).exists()
        assert not list(directory.glob("store.db*"))


async def test_a_trial_records_what_its_run_used(
    tmp_path: Path, bundles: dict[str, Bundle], monkeypatch: pytest.MonkeyPatch
) -> None:
    used = {"input_tokens": "1200", "output_tokens": "34", "cost_usd": "0.05"}
    harness = harness_mock()
    harness.run.return_value = AgentResult(output="", metadata=used)
    monkeypatch.setattr("evals.sandbox.trial.create_harness", lambda *a, **k: harness)
    seen: list[TrialRecord] = []

    await run_experiment(
        _experiment(["same"], [_arm("a")]),
        tmp_path / "experiment",
        {"same": bundles["same"]},
        {"a": InProcessExecutor()},
        seen.append,
    )

    [record] = seen
    assert record.run is not None
    assert (record.run.input_tokens, record.run.output_tokens, record.run.cost_usd) == (
        1200,
        34,
        "0.05",
    )


async def test_an_experiment_stops_once_the_sign_in_stops_serving_a_trial(
    tmp_path: Path, bundles: dict[str, Bundle], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The trials not yet started would meet the same sign-in."""
    harness = harness_mock()
    harness.run.return_value = AgentResult(
        output="", exit_code=1, error="usage limit reached", error_type="rate_limit"
    )
    monkeypatch.setattr("evals.sandbox.trial.create_harness", lambda *a, **k: harness)
    experiment = _experiment(list(bundles), [_arm("a"), _arm("b")])
    exp_dir = tmp_path / "experiment"
    seen: list[TrialRecord] = []

    stopped_by = await run_experiment(
        experiment,
        exp_dir,
        bundles,
        {"a": InProcessExecutor(), "b": InProcessExecutor()},
        seen.append,
    )

    assert stopped_by is not None and seen == [stopped_by]
    assert isinstance(stopped_by.outcome, TrialOutput)
    assert stopped_by.outcome.error_type == "rate_limit"
    # The run's own account of it: for a plan at its limit, where to manage usage.
    assert stopped_by.run is not None and stopped_by.run.error == "usage limit reached"
    assert load_experiment(exp_dir)[1] == seen
    assert len(list((exp_dir / "trials").glob("*/*"))) == 1


async def test_a_trial_that_cannot_start_leaves_no_store_behind(
    tmp_path: Path, bundles: dict[str, Bundle]
) -> None:
    bundle = bundles["same"]
    bundle.slice_gz.write_bytes(bundle.slice_gz.read_bytes()[:1000])
    exp_dir = tmp_path / "experiment"

    with pytest.raises(EOFError):
        await run_experiment(
            _experiment(["same"], [_arm("a")]),
            exp_dir,
            {"same": bundle},
            {"a": InProcessExecutor()},
            lambda _: None,
        )

    assert list(trial_dir(exp_dir, "same", "a").iterdir()) == []


class _CutShortExecutor:
    """A trial whose run had a call refused, written as a run writes it."""

    async def run(self, spec: TrialSpec, trial_dir: Path) -> TrialOutput:
        async with (
            await TrackingStore.create(db_path=spec.store) as store,
            store.agent_run(
                agent_type=spec.role,
                session_id=spec.session_id,
                cycle_id=spec.cycle_id,
                prompt=format_stored_prompt("system", "user"),
            ) as run,
        ):
            for refused in (True, False):
                await store.log_tool_call(
                    spec.cycle_id,
                    "get_cycle_events",
                    "{}",
                    1,
                    role=spec.role,
                    run_id=run.id,
                    refused=refused,
                )
        return TrialOutput(run_id=run.id, error_type="timeout", timeout_seconds=1080.0)


async def test_a_trial_records_its_time_budget_and_the_calls_it_was_refused(
    tmp_path: Path, bundles: dict[str, Bundle]
) -> None:
    seen: list[TrialRecord] = []

    stopped_by = await run_experiment(
        _experiment(["same"], [_arm("a")]),
        tmp_path / "experiment",
        {"same": bundles["same"]},
        {"a": _CutShortExecutor()},
        seen.append,
    )

    # Running out of time is the trial's own result, not a reason to stop.
    [record] = seen
    assert stopped_by is None and record.run is not None
    assert isinstance(record.outcome, TrialOutput)
    assert (record.outcome.timeout_seconds, record.run.refused_calls) == (1080.0, 1)


async def test_an_arm_on_its_own_mandate_gathers_with_its_own_strategy(
    tmp_path: Path, bundles: dict[str, Bundle]
) -> None:
    own = tmp_path / "own"
    shutil.copytree(bundles["same"].strategies, own)
    mandate = own / f"{STRATEGY}.yml"
    mandate.write_text(mandate.read_text().replace("grow the portfolio", "beat the index"))
    seen: list[TrialRecord] = []

    await run_experiment(
        _experiment(["same"], [_arm("frozen"), _arm("own", own)]),
        tmp_path / "experiment",
        {"same": bundles["same"]},
        {"frozen": InProcessExecutor(), "own": InProcessExecutor()},
        seen.append,
    )

    assert {r.arm: r.run.user_matches_prod for r in seen if r.run} == {
        "frozen": True,
        "own": False,
    }


def _spec(bundle: Bundle, store: Path, model: ArmModel = NOOP) -> TrialSpec:
    return bundle.scenario.trial_spec(
        store=store, strategies=bundle.strategies, model=model, inputs=bundle.root
    )


async def test_a_subprocess_trial_runs_the_worktrees_code(
    tmp_path: Path, bundles: dict[str, Bundle]
) -> None:
    bundle = bundles["same"]
    trial = tmp_path / "trial"
    trial.mkdir()
    bundle.unpack_slice(trial / "store.db")
    sha = "f" * 40
    executor = SubprocessExecutor(Checkout(sha=sha, path=PROJECT_ROOT), NoModel())

    outcome = await executor.run(_spec(bundle, trial / "store.db"), trial)

    assert isinstance(outcome, TrialOutput) and outcome.run_id is not None
    async with await TrackingStore.create(db_path=trial / "store.db") as store:
        run = await store.get_agent_run(outcome.run_id)
    assert run is not None and run["build_sha"] == sha
    assert (trial / "home").is_dir() and (trial / SPEC_FILE).exists()


async def test_a_subprocess_trial_refuses_code_from_outside_the_worktree(
    tmp_path: Path, bundles: dict[str, Bundle]
) -> None:
    elsewhere = tmp_path / "elsewhere"
    (elsewhere / "src").mkdir(parents=True)
    # An environment and an evals whose printer is another checkout's.
    (elsewhere / ".venv").symlink_to(PROJECT_ROOT / ".venv")
    (elsewhere / "evals").symlink_to(PROJECT_ROOT / "evals")
    trial = tmp_path / "trial"
    trial.mkdir()
    executor = SubprocessExecutor(Checkout(sha="e" * 40, path=elsewhere), NoModel())

    outcome = await executor.run(_spec(bundles["same"], trial / "store.db"), trial)

    assert isinstance(outcome, ExecutorFailure) and outcome.returncode == 1
    assert f"printer imported from {PROJECT_ROOT / 'src'}" in outcome.detail


@pytest.fixture
def spawned(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """The keyword arguments a trial's process was spawned with; it exits 3 at once."""
    captured: dict[str, Any] = {}

    class _Exited:
        async def wait(self) -> int:
            return 3

    async def spawn(program: str, *_: object, **kwargs: Any) -> _Exited:
        captured.update(kwargs, program=program)
        return _Exited()

    monkeypatch.setattr("evals.executors.asyncio.create_subprocess_exec", spawn)
    return captured


async def test_a_subprocess_trial_inherits_no_secrets_and_no_route_out(
    tmp_path: Path,
    bundles: dict[str, Bundle],
    spawned: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "secret")
    sha = "f" * 40

    outcome = await SubprocessExecutor(Checkout(sha=sha, path=tmp_path), NoModel()).run(
        _spec(bundles["same"], tmp_path / "s.db"), tmp_path
    )

    assert isinstance(outcome, ExecutorFailure) and outcome.returncode == 3
    env = spawned["env"]
    assert "CLAUDE_CODE_OAUTH_TOKEN" not in env and "ALPACA_API_KEY" not in env
    assert env["HTTPS_PROXY"] == env["http_proxy"] == "http://127.0.0.1:9"
    assert env["NO_PROXY"] == env["no_proxy"] == "127.0.0.1,localhost"
    assert (env["PYTHONPATH"], env["BUILD_SHA"]) == (
        f"{tmp_path}{os.pathsep}{tmp_path / 'src'}",
        sha,
    )
    # The model is shown paths under its home: one that names nothing of the
    # trial while it runs, kept with the trial once it has ended.
    home = Path(env["HOME"])
    assert spawned["cwd"] == home and tmp_path.name not in str(home)
    assert not home.exists() and (tmp_path / "home").is_dir()
    assert spawned["program"] == str(tmp_path / ".venv" / "bin" / "python")
    assert env["PATH"].startswith(f"{tmp_path / '.venv' / 'bin'}{os.pathsep}")
    # Its own process group, so a deadline kill reaches everything it spawned.
    assert spawned["start_new_session"] is executors.POSIX


class _Hung:
    """A trial's process that runs until it is killed."""

    def __init__(self) -> None:
        self.killed = asyncio.Event()

    async def wait(self) -> int:
        await self.killed.wait()
        return -9


@pytest.fixture
def hung(monkeypatch: pytest.MonkeyPatch) -> _Hung:
    """Every process a trial spawns, which a kill of its tree ends."""
    process = _Hung()

    async def spawn(*_: object, **__: Any) -> _Hung:
        return process

    monkeypatch.setattr("evals.executors.asyncio.create_subprocess_exec", spawn)
    monkeypatch.setattr(executors, "kill_process_tree", lambda tree: tree.killed.set())
    return process


async def test_a_subprocess_trial_past_its_deadline_is_killed_with_its_children(
    tmp_path: Path, bundles: dict[str, Bundle], monkeypatch: pytest.MonkeyPatch, hung: _Hung
) -> None:
    monkeypatch.setattr(executors, "_TRIAL_DEADLINE_SECONDS", 0.05)
    spec = _spec(bundles["same"], tmp_path / "s.db")

    executor = SubprocessExecutor(Checkout(sha="f" * 40, path=tmp_path), NoModel())
    outcome = await executor.run(spec, tmp_path)

    assert outcome == ExecutorFailure(returncode=None, detail="killed at its deadline")
    assert hung.killed.is_set()


async def test_a_review_trial_outlasts_the_other_roles_deadline(
    tmp_path: Path, bundles: dict[str, Bundle], monkeypatch: pytest.MonkeyPatch
) -> None:
    class _Slow:
        async def wait(self) -> int:
            await asyncio.sleep(0.2)
            return 3

    async def spawn(*_: object, **__: Any) -> _Slow:
        return _Slow()

    monkeypatch.setattr("evals.executors.asyncio.create_subprocess_exec", spawn)
    monkeypatch.setattr(executors, "_TRIAL_DEADLINE_SECONDS", 0.05)
    review = _spec(bundles["same"], tmp_path / "s.db").model_copy(
        update={"role": AgentRole.DREAMER}
    )

    executor = SubprocessExecutor(Checkout(sha="f" * 40, path=tmp_path), NoModel())
    outcome = await executor.run(review, tmp_path)

    assert isinstance(outcome, ExecutorFailure) and outcome.returncode == 3


async def test_claude_access_is_env_prods_sign_in_without_an_api_key(tmp_path: Path) -> None:
    with pytest.raises(
        ModelAccessError,
        match=r"No Claude sign-in in \.env\.prod: set ANTHROPIC_API_KEY or CLAUDE_CODE_OAUTH_TOKEN",
    ):
        model_access(AgentHarnessType.CLAUDE_AGENT_SDK, tmp_path)
    # A blank key is unset, as the product reads it.
    (tmp_path / ".env.prod").write_text(
        "ALPACA_API_KEY=key\nANTHROPIC_API_KEY=\n"
        "CLAUDE_CODE_OAUTH_TOKEN=sk-ant-a\nCLAUDE_CODE_OAUTH_LABEL=a\n"
    )

    access = model_access(AgentHarnessType.CLAUDE_AGENT_SDK, tmp_path)

    assert access.label == "a"
    env, runs_for = await access.install(tmp_path, 600.0)
    assert runs_for == 600.0
    assert (
        env.items()
        >= {"CLAUDE_CODE_OAUTH_TOKEN": "sk-ant-a", "CLAUDE_CODE_OAUTH_LABEL": "a"}.items()
    )


async def test_claude_access_is_env_prods_api_key_when_it_sets_one(tmp_path: Path) -> None:
    (tmp_path / ".env.prod").write_text(
        "ANTHROPIC_API_KEY=sk-ant-api-a\nCLAUDE_CODE_OAUTH_TOKEN=sk-ant-a\n"
    )

    access = model_access(AgentHarnessType.CLAUDE_AGENT_SDK, tmp_path)

    assert access.label == "Anthropic API key"
    env, runs_for = await access.install(tmp_path, 600.0)
    assert runs_for == 600.0
    assert env["ANTHROPIC_API_KEY"] == "sk-ant-api-a"
    assert "CLAUDE_CODE_OAUTH_TOKEN" not in env
    assert env["CLAUDE_CONFIG_DIR"] == str(tmp_path / ".claude")
    assert env["NO_PROXY"] == env["no_proxy"] == "127.0.0.1,localhost,api.anthropic.com"


async def test_a_claude_trial_gets_its_sign_in_own_config_and_only_the_model_api(
    tmp_path: Path, bundles: dict[str, Bundle], spawned: dict[str, Any]
) -> None:
    sign_in = {"CLAUDE_CODE_OAUTH_TOKEN": "sk-ant-a", "CLAUDE_CODE_OAUTH_LABEL": "a"}
    access = ClaudeAccess(tuple(sign_in.items()), "a")
    executor = SubprocessExecutor(Checkout(sha="f" * 40, path=tmp_path), access)

    await executor.run(_spec(bundles["same"], tmp_path / "s.db", CLAUDE), tmp_path)

    env = spawned["env"]
    assert env.items() >= sign_in.items()
    # Its own config dir: a local Claude login can't stand in for the sign-in.
    assert env["CLAUDE_CONFIG_DIR"] == str(Path(env["HOME"]) / ".claude")
    assert env["NO_PROXY"] == env["no_proxy"] == "127.0.0.1,localhost,api.anthropic.com"
    assert env["HTTPS_PROXY"] == env["https_proxy"] == "http://127.0.0.1:9"


@pytest.fixture
def signed_in(tmp_path: Path) -> AuthFiles:
    """This machine's own ChatGPT sign-in."""
    files = AuthFiles(tmp_path / "auth")
    save_record(files, make_sign_in_record(files))
    return files


def _plan(files: AuthFiles, now: float, endpoint: TokenEndpoint | None = None) -> OpenAIPlan:
    """The plan access over *files* at *now*, refreshing at *endpoint*."""
    endpoint = endpoint or TokenEndpoint(httpx.ConnectError("no refresh expected"))
    auth = ChatGPTPlanAuth(
        files,
        web_search=False,
        user_agent="printer/test",
        http=endpoint.client(),
        clock=lambda: now,
    )
    return OpenAIPlan(auth)


# custom_openai's settings beside its auth, by their CUSTOM_OPENAI__ names.
_RUN_SETTINGS = ("CONTEXT_WINDOW", "WEB_SEARCH", "MODEL", "EFFORT")


def test_custom_openai_access_follows_the_auth_mode_as_the_product_does(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, signed_in: AuthFiles
) -> None:
    for name in ("AUTH_MODE", "API_KEY", "BASE_URL", *_RUN_SETTINGS):
        monkeypatch.delenv(f"CUSTOM_OPENAI__{name}", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-stray")
    nowhere = AuthFiles(tmp_path / "no-auth")
    # Unset: this machine's own ChatGPT sign-in, which must be there.
    with pytest.raises(
        ModelAccessError,
        match=r"^No ChatGPT sign-in\. Sign in on this machine: `uv run printer setup` "
        r"\(Continue with ChatGPT\)$",
    ):
        model_access(AgentHarnessType.CUSTOM_OPENAI, tmp_path, nowhere)
    assert isinstance(model_access(AgentHarnessType.CUSTOM_OPENAI, tmp_path, signed_in), OpenAIPlan)
    # Never another machine's record (prod's): its refusal names its own fix, once.
    foreign = AuthFiles(tmp_path / "foreign")
    save_record(foreign, make_sign_in_record(foreign, ext_agent_host_id="urn:uuid:prod"))
    with pytest.raises(ModelAccessError, match="for another machine: sign in again") as refused:
        model_access(AgentHarnessType.CUSTOM_OPENAI, tmp_path, foreign)
    assert "Sign in on this machine" not in str(refused.value)
    # api_key: the key in .env or the environment, which wins.
    (tmp_path / ".env").write_text("CUSTOM_OPENAI__AUTH_MODE=api_key\n")
    with pytest.raises(ModelAccessError, match="CUSTOM_OPENAI__API_KEY is required"):
        model_access(AgentHarnessType.CUSTOM_OPENAI, tmp_path, signed_in)
    (tmp_path / ".env").write_text(
        "CUSTOM_OPENAI__AUTH_MODE=api_key\nCUSTOM_OPENAI__API_KEY=sk-env\n"
    )
    assert model_access(AgentHarnessType.CUSTOM_OPENAI, tmp_path, nowhere) == OpenAIApiKey("sk-env")
    monkeypatch.setenv("CUSTOM_OPENAI__API_KEY", "sk-shell")
    monkeypatch.setenv("CUSTOM_OPENAI__BASE_URL", "http://127.0.0.1:8000/v1/")
    access = model_access(AgentHarnessType.CUSTOM_OPENAI, tmp_path, nowhere)
    assert access == OpenAIApiKey("sk-shell", "http://127.0.0.1:8000/v1")
    assert "sk-shell" not in repr(access)
    # A sign-in works against OpenAI alone.
    monkeypatch.setenv("CUSTOM_OPENAI__AUTH_MODE", "chatgpt")
    with pytest.raises(ModelAccessError, match="applies to CUSTOM_OPENAI__AUTH_MODE=api_key only"):
        model_access(AgentHarnessType.CUSTOM_OPENAI, tmp_path, signed_in)


async def test_a_custom_openai_trial_gets_its_endpoints_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CUSTOM_OPENAI__AUTH_MODE", "api_key")
    monkeypatch.setenv("CUSTOM_OPENAI__API_KEY", "placeholder")
    monkeypatch.setenv("CUSTOM_OPENAI__BASE_URL", "http://127.0.0.1:11434/v1")
    monkeypatch.delenv("CUSTOM_OPENAI__WEB_SEARCH", raising=False)
    monkeypatch.delenv("CUSTOM_OPENAI__EFFORT", raising=False)
    monkeypatch.setenv("CUSTOM_OPENAI__MODEL", "qwen3:32b")
    (tmp_path / ".env").write_text("CUSTOM_OPENAI__CONTEXT_WINDOW=32768\n")
    access = model_access(AgentHarnessType.CUSTOM_OPENAI, tmp_path)
    env, _ = await access.install(tmp_path, 600.0)
    assert (env["CUSTOM_OPENAI__CONTEXT_WINDOW"], env["CUSTOM_OPENAI__MODEL"]) == (
        "32768",
        "qwen3:32b",
    )
    assert not {"CUSTOM_OPENAI__WEB_SEARCH", "CUSTOM_OPENAI__EFFORT"} & env.keys()


@pytest.mark.parametrize(
    "auth",
    [
        "CUSTOM_OPENAI__AUTH_MODE=chatgpt\n",
        (
            "CUSTOM_OPENAI__AUTH_MODE=api_key\nCUSTOM_OPENAI__API_KEY=placeholder\n"
            "CUSTOM_OPENAI__BASE_URL=http://127.0.0.1:11434/v1\n"
        ),
    ],
    ids=["plan", "api-key"],
)
async def test_a_custom_openai_trial_runs_with_the_settings_the_product_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, signed_in: AuthFiles, auth: str
) -> None:
    """In either auth mode, the product reads these beside it: the trial resolves them
    as the product does."""
    for name in ("AUTH_MODE", "API_KEY", "BASE_URL", *_RUN_SETTINGS):
        monkeypatch.delenv(f"CUSTOM_OPENAI__{name}", raising=False)
    # This machine's sign-in at the fakes' "now", so no token is refreshed.
    never = TokenEndpoint(httpx.ConnectError("no refresh expected"))
    signed = functools.partial(ChatGPTPlanAuth, http=never.client(), clock=lambda: SIGNED_IN_AT)
    monkeypatch.setattr(executors, "ChatGPTPlanAuth", signed)
    (tmp_path / ".env").write_text(
        auth + "CUSTOM_OPENAI__CONTEXT_WINDOW=32768\nCUSTOM_OPENAI__WEB_SEARCH=false\n"
        "CUSTOM_OPENAI__MODEL=gpt-6-luna\nCUSTOM_OPENAI__EFFORT=none\n"
    )
    product = Settings(_env_file=tmp_path / ".env")  # type: ignore[call-arg]
    access = model_access(AgentHarnessType.CUSTOM_OPENAI, tmp_path, signed_in)
    env, _ = await access.install(tmp_path, 600.0)
    await access.aclose()

    for name, value in env.items():
        if name.startswith("CUSTOM_OPENAI__"):
            monkeypatch.setenv(name, value)
    trial = Settings(_env_file=None)  # type: ignore[call-arg]
    auth_fields = {"auth_mode", "api_key", "base_url"}
    assert trial.custom_openai.model_dump(exclude=auth_fields) == {
        "web_search": False,
        "context_window": 32768,
        "model": "gpt-6-luna",
        "effort": "none",
    }
    assert trial.custom_openai.base_url == product.custom_openai.base_url
    assert trial.models.custom_openai == product.models.custom_openai
    custom = AgentHarnessType.CUSTOM_OPENAI
    assert trial.web_search_for(custom) is product.web_search_for(custom) is False


async def test_a_custom_openai_trial_reaches_only_its_endpoint_with_the_key(
    tmp_path: Path, bundles: dict[str, Bundle], spawned: dict[str, Any]
) -> None:
    access = OpenAIApiKey("sk-trial")
    trial = tmp_path / "trial"
    trial.mkdir()
    executor = SubprocessExecutor(Checkout(sha="f" * 40, path=tmp_path), access)

    await executor.run(_spec(bundles["same"], trial / "s.db", GPT), trial)

    env = spawned["env"]
    assert (env["CUSTOM_OPENAI__AUTH_MODE"], env["CUSTOM_OPENAI__API_KEY"]) == (
        "api_key",
        "sk-trial",
    )
    assert "CUSTOM_OPENAI__BASE_URL" not in env and PLAN_TOKEN_ENV not in env
    assert env["NO_PROXY"] == env["no_proxy"] == "127.0.0.1,localhost,api.openai.com"


async def test_a_plan_trial_gets_an_access_token_and_never_the_sign_in(
    tmp_path: Path, bundles: dict[str, Bundle], spawned: dict[str, Any], signed_in: AuthFiles
) -> None:
    endpoint = TokenEndpoint(token_response(2))
    plan = _plan(signed_in, SIGNED_IN_AT, endpoint)
    trial = tmp_path / "trial"
    trial.mkdir()
    executor = SubprocessExecutor(Checkout(sha="f" * 40, path=tmp_path), plan)

    await executor.run(_spec(bundles["same"], trial / "s.db", GPT), trial)

    env = spawned["env"]
    # Signed as an API key is, with the plan's token, to the plan's endpoint alone, and
    # marked as the plan's, so its requests take the plan route's shape.
    assert (env["CUSTOM_OPENAI__AUTH_MODE"], env["CUSTOM_OPENAI__API_KEY"]) == (
        "api_key",
        "access-1",
    )
    assert env[PLAN_TOKEN_ENV] == "1"
    assert "CUSTOM_OPENAI__BASE_URL" not in env
    assert env["NO_PROXY"] == env["no_proxy"] == "127.0.0.1,localhost,api.openai.com"
    assert endpoint.forms == []
    # Nothing else of the sign-in reaches the trial, nor the token a file of it.
    secrets = ("refresh-1", "id-token-secret")
    assert not any(secret in value for value in env.values() for secret in secrets)
    written = [path.read_bytes() for path in trial.rglob("*") if path.is_file()]
    assert written
    assert not any(s.encode() in data for data in written for s in (*secrets, "access-1"))
    # Its agents never see the token: the denylist that strips an API key strips it.
    sanitize_agent_env(env)
    assert "access-1" not in env.values()


async def test_a_plan_token_is_renewed_before_a_trial_it_would_not_outlast(
    tmp_path: Path, bundles: dict[str, Bundle], spawned: dict[str, Any], signed_in: AuthFiles
) -> None:
    # 500 s left: short of a trial's 600 s deadline.
    endpoint = TokenEndpoint(token_response(2))
    plan = _plan(signed_in, SIGNED_IN_AT + 3100, endpoint)
    executor = SubprocessExecutor(Checkout(sha="f" * 40, path=tmp_path), plan)

    for n in range(2):
        trial = tmp_path / f"trial-{n}"
        trial.mkdir()
        await executor.run(_spec(bundles["same"], trial / "s.db", GPT), trial)
        assert spawned["env"]["CUSTOM_OPENAI__API_KEY"] == "access-2"

    # One refresh, saved, so this machine's other processes stay on the chain.
    assert len(endpoint.forms) == 1
    saved = load_record(signed_in)
    assert saved is not None and saved.refresh_token == "refresh-2"
    await plan.aclose()


async def test_a_token_endpoint_outage_leaves_trials_the_token_while_it_lasts(
    tmp_path: Path, bundles: dict[str, Bundle], spawned: dict[str, Any], signed_in: AuthFiles
) -> None:
    # 500 s left: a refresh is due before a 600 s trial, and it fails.
    endpoint = TokenEndpoint(httpx.ConnectError("down"))
    plan = _plan(signed_in, SIGNED_IN_AT + 3100, endpoint)
    trial = tmp_path / "trial"
    trial.mkdir()

    outcome = await SubprocessExecutor(Checkout(sha="f" * 40, path=tmp_path), plan).run(
        _spec(bundles["same"], trial / "s.db", GPT), trial
    )

    # The trial ran on the current token; the run goes on.
    assert spawned["env"]["CUSTOM_OPENAI__API_KEY"] == "access-1"
    assert isinstance(outcome, ExecutorFailure) and not outcome.no_access
    assert len(endpoint.forms) == 1


async def test_a_review_still_running_when_its_plan_token_lapses_is_ended_then(
    tmp_path: Path,
    bundles: dict[str, Bundle],
    monkeypatch: pytest.MonkeyPatch,
    signed_in: AuthFiles,
    hung: _Hung,
) -> None:
    monkeypatch.setattr(executors, "_PLAN_TOKEN_RUNWAY_SECONDS", 0.01)
    # 0.05 s left short of the lapse margin: past the runway, so no refresh, and well
    # short of a review's deadline.
    endpoint = TokenEndpoint(token_response(2))
    plan = _plan(signed_in, SIGNED_IN_AT + 3600 - 10 - 0.05, endpoint)
    review = _spec(bundles["same"], tmp_path / "s.db", GPT).model_copy(
        update={"role": AgentRole.DREAMER}
    )

    outcome = await SubprocessExecutor(Checkout(sha="f" * 40, path=tmp_path), plan).run(
        review, tmp_path
    )

    assert isinstance(outcome, ExecutorFailure) and not outcome.no_access
    assert outcome.detail.startswith("killed when its ChatGPT plan login lapsed")
    assert hung.killed.is_set() and endpoint.forms == []


async def test_a_sign_in_lost_mid_run_stops_it_before_the_next_trial(
    tmp_path: Path, bundles: dict[str, Bundle], spawned: dict[str, Any], signed_in: AuthFiles
) -> None:
    endpoint = TokenEndpoint(httpx.Response(400, json={"error": "invalid_grant"}))
    plan = _plan(signed_in, SIGNED_IN_AT + 3100, endpoint)
    executor = SubprocessExecutor(Checkout(sha="f" * 40, path=tmp_path), plan)
    seen: list[TrialRecord] = []

    stopped_by = await run_experiment(
        _experiment(list(bundles), [_arm("a")]),
        tmp_path / "experiment",
        bundles,
        {"a": executor},
        seen.append,
    )

    assert stopped_by is not None and seen == [stopped_by]
    outcome = stopped_by.outcome
    assert isinstance(outcome, ExecutorFailure) and outcome.no_access
    # The product's own reason, with how to sign in again.
    assert outcome.detail.startswith("The ChatGPT sign-in was lost. Sign in with ChatGPT:")
    assert "`printer setup`" in outcome.detail
    # No trial process started, and the chain was tried once.
    assert "program" not in spawned and len(endpoint.forms) == 1


async def test_a_plan_token_signs_a_trials_requests_as_the_plan_does(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, signed_in: AuthFiles
) -> None:
    """The trial signs as an API key does, with the plan's token: the request the plan's
    own auth sends, tools in the plan's shape, and a usage limit read as the plan's cap."""
    env, _ = await _plan(signed_in, SIGNED_IN_AT).install(tmp_path, 600.0)
    for name, value in env.items():
        if name.startswith("CUSTOM_OPENAI__") or name == PLAN_TOKEN_ENV:
            monkeypatch.setenv(name, value)
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    own = ChatGPTPlanAuth(
        signed_in, web_search=True, user_agent=user_agent(settings), clock=lambda: SIGNED_IN_AT
    )
    sent: list[httpx.Request] = []

    async def api(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(429, json={"error": {"code": "usage_limit_reached"}})

    tool = ToolSchema(name="get_quote", description="Quote.", input_schema={"type": "object"})
    for auth in (own, child_openai_auth(settings)):
        provider = OpenAIResponsesProvider("gpt-6-sol", "low", auth=auth)
        provider._client = httpx.AsyncClient(transport=httpx.MockTransport(api))
        template = provider.prepare(system="s", tools=[tool], cache_key="conversation")
        user = [Message(role="user", content=[TextBlock(text="u")])]
        [*_, last] = [event async for event in provider.stream(template=template, messages=user)]
        await provider.aclose()
        assert isinstance(last, ProviderErrorEvent) and last.kind == "rate_limit"
        assert last.message.startswith("ChatGPT usage limit reached")

    plans, trials = sent
    assert trials.url == plans.url == "https://api.openai.com/v1/responses"
    per_request = {"content-length"}

    def signed(request: httpx.Request) -> dict[str, str]:
        return {k: v for k, v in request.headers.items() if k not in per_request}

    assert signed(trials) == signed(plans)
    assert trials.headers["authorization"] == "Bearer access-1"
    assert body_of(trials) == body_of(plans)
    assert body_of(trials)["tools"][0]["type"] == "namespace"


async def test_a_judge_call_on_the_plan_gets_its_access_token_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, signed_in: AuthFiles
) -> None:
    seen: dict[str, str] = {}

    class _Exited:
        async def wait(self) -> int:
            return 0

    async def spawn(*args: str, **kwargs: Any) -> _Exited:
        seen.update(kwargs["env"])
        Path(args[-1]).write_text("VERDICT: X")
        return _Exited()

    monkeypatch.setattr("evals.executors.asyncio.create_subprocess_exec", spawn)
    completer = IsolatedCompleter(GPT, _plan(signed_in, SIGNED_IN_AT), timeout=30)

    assert await completer("p", tmp_path / "w") == "VERDICT: X"
    assert seen["CUSTOM_OPENAI__API_KEY"] == "access-1"
    assert "refresh-1" not in "".join(seen.values())


async def test_a_claude_completion_gets_the_sign_in_and_only_the_model_api(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[dict[str, str]] = []

    class _Exited:
        async def wait(self) -> int:
            return 0

    async def spawn(*args: str, **kwargs: Any) -> _Exited:
        seen.append(kwargs["env"])
        assert args[0] == sys.executable
        assert kwargs["env"]["HOME"] == str(kwargs["cwd"])
        Path(args[-1]).write_text("VERDICT: X")
        return _Exited()

    monkeypatch.setattr("evals.executors.asyncio.create_subprocess_exec", spawn)
    sign_in = {"CLAUDE_CODE_OAUTH_TOKEN": "sk-ant-a", "CLAUDE_CODE_OAUTH_LABEL": "a"}
    completer = IsolatedCompleter(CLAUDE, ClaudeAccess(tuple(sign_in.items()), "a"), timeout=30)

    assert await completer("p", tmp_path / "w") == "VERDICT: X"

    (env,) = seen
    assert env.items() >= sign_in.items()
    assert env["NO_PROXY"] == "127.0.0.1,localhost,api.anthropic.com"


@pytest.mark.parametrize("key", [None, "sk-ant-api-a"])
async def test_a_completion_child_bills_the_api_key_it_is_handed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, key: str | None
) -> None:
    """As the product does: a key bills the call, else the sign-in serves it."""
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "sk-ant-a")
    if key is None:
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    else:
        monkeypatch.setenv("ANTHROPIC_API_KEY", key)
    built: dict[str, Any] = {}

    class _Answering:
        async def complete(self, prompt: str, **_: Any) -> CompletionResult:
            return CompletionResult(text="VERDICT: X")

        async def aclose(self) -> None:
            return None

    def create(*_: Any, **kwargs: Any) -> _Answering:
        built.update(kwargs)
        return _Answering()

    monkeypatch.setattr(complete_child, "create_harness", create)
    request = tmp_path / "request.json"
    request.write_text(
        json.dumps({"model": CLAUDE.model_dump(mode="json"), "prompt": "p", "timeout": 30})
    )

    await complete_child.complete(request, tmp_path / "response.txt")

    api_key = built["claude_api_key"]
    assert (api_key and api_key.get_secret_value()) == key
    assert (AgentHarnessType.CLAUDE_AGENT_SDK in built["credentials"]) is (key is None)
    assert (tmp_path / "response.txt").read_text() == "VERDICT: X"


async def test_a_completion_runs_in_a_child_of_its_own(tmp_path: Path) -> None:
    completer = IsolatedCompleter(NOOP, NoModel(), timeout=30)

    # The no-op harness answers every prompt with nothing.
    assert await completer("Which is better?", tmp_path / "w") is None

    assert completer.unanswered == 1
    request = json.loads((tmp_path / "w" / "request.json").read_text())
    assert (request["prompt"], request["model"]["harness"]) == ("Which is better?", "noop")
    assert (tmp_path / "w" / "response.txt").read_text() == ""


def _decided(scenario_id: str, arm: str, result: dict[str, Any] | None) -> TrialRecord:
    run = TrialRun(
        status="completed",
        user_sha256="u",
        system_sha256="s",
        user_matches_prod=True,
        system_matches_prod=True,
        result=result,
    )
    return TrialRecord(
        experiment_id="exp",
        scenario_id=scenario_id,
        arm=arm,
        arm_sha=arm * 40,
        duration_seconds=1.0,
        outcome=TrialOutput(run_id="run"),
        run=run,
    )


def test_stored_records_from_another_commit_load(tmp_path: Path) -> None:
    experiment = _experiment(["s"], [_arm("a")])
    (tmp_path / EXPERIMENT_FILE).write_text(experiment.model_dump_json())
    record = _decided("s", "a", None)
    stored = json.loads(record.model_dump_json())
    stored["outcome"]["reported_elsewhere"] = {}
    (tmp_path / RESULTS_FILE).write_text(json.dumps(stored) + "\n")

    assert load_experiment(tmp_path) == (experiment, [record])


def test_a_trial_names_its_sign_in_when_it_was_not_serving() -> None:
    def state(down: Literal["capped", "refused"] | None) -> str:
        outcome = TrialOutput(run_id="run", error_type="rate_limit", sign_in_down=down)
        record = _decided("s", "a", None).model_copy(update={"outcome": outcome})
        return _trial_state(record, "subscription")

    assert state("capped").endswith(
        "; ended on rate_limit; [yellow]not serving: subscription capped[/yellow]"
    )
    assert state(None).endswith("; ended on rate_limit")


def test_paired_decisions_count_disagreements_on_trials_both_arms_decided() -> None:
    records = [
        *(_decided(f"s{i}", "head", {"should_dream": False, "reason": "x"}) for i in range(7)),
        *(_decided(f"s{i}", "revert", {"should_dream": True, "reason": "y"}) for i in range(6)),
        _decided("s6", "revert", {"should_dream": False}),
        # Unpaired: only one arm produced a decision.
        _decided("s7", "head", {"should_dream": True}),
        _decided("s7", "revert", None),
    ]

    assert paired_decisions(["head", "revert"], records) == [
        PairedDecision(
            decision="should_dream",
            arms=("head", "revert"),
            pairs=7,
            yes=(0, 6),
            only=(0, 6),
            # Two-sided exact: 2 * (1/2)^6.
            p_value=0.03125,
        )
    ]


def test_arms_meet_prod_only_on_its_prompt_and_its_model() -> None:
    def scenario(run_id: str, prod_yes: bool, harness: str) -> Scenario:
        return make_scenario(
            run_id=run_id,
            session_id="s1",
            cycle_id="c",
            as_of=NOW,
            prod_result_json=json.dumps({"should_dream": prod_yes, "reason": "r"}),
            prod_model=ProdModel(harness=harness, model="m", effort="low"),
        )

    scenarios = {
        s.run_id: s
        for s in (
            scenario("same", False, "claude_agent_sdk"),
            scenario("other-model", False, "custom_openai"),
            # A harness prod ran before it was removed.
            scenario("removed-harness", False, "claude_code"),
            scenario("drifted", False, "claude_agent_sdk"),
        )
    }
    drifted = _decided("drifted", "head", {"should_dream": True})
    assert drifted.run is not None
    records = [
        _decided("same", "head", {"should_dream": True}),
        _decided("other-model", "head", {"should_dream": True}),
        _decided("removed-harness", "head", {"should_dream": True}),
        drifted.model_copy(
            update={"run": drifted.run.model_copy(update={"user_matches_prod": False})}
        ),
    ]
    head = Arm(name="head", source="HEAD", sha="h" * 40, model=CLAUDE)

    assert against_prod([head], records, scenarios) == [
        PairedDecision(
            decision="should_dream",
            arms=("head", "prod"),
            pairs=1,
            yes=(1, 0),
            only=(1, 0),
            p_value=1.0,
        )
    ]


def test_paired_decisions_without_disagreement_are_not_significant() -> None:
    records = [_decided("s", arm, {"should_dream": True}) for arm in ("a", "b")]

    (only,) = paired_decisions(["a", "b"], records)

    assert (only.pairs, only.only, only.p_value) == (1, (0, 0), 1.0)

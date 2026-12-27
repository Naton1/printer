"""Eval trials run in process: the arm's MCP served on loopback, the role's input
rebuilt at the trial's instant, the role run through prod's own functions."""

import json
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport
from pydantic import ValidationError

from evals.sandbox import require_checkout
from evals.sandbox.spec import (
    DOCUMENT_FILE,
    FETCH_FILE,
    ArmModel,
    FetchRequest,
    Skip,
    TrialOutput,
    TrialSpec,
)
from evals.sandbox.trial import run_trial, trial_settings
from printer.agents.sleep.dreamer import gather_review
from printer.agents.subagents.spec import SubagentSpec
from printer.config import Settings
from printer.core.strategy import _strategies_dir, load_strategy
from printer.harnesses.base import AgentResult, CompletionResult
from printer.mcp.run_context import McpConfig
from printer.mcp.tools.meta.structured_output import SUBMIT_FN_NAME
from printer.support.credentials import Credential, Credentials
from printer.support.paths import PROJECT_ROOT
from printer.support.types import AgentHarnessType, AgentRole, KalshiVenue, TradingMode
from printer.support.utils import DATETIME_FORMAT_FULL, split_stored_prompt
from printer.tracking.models import CycleStatus
from printer.tracking.store import TrackingStore
from tests.helpers import (
    backdate_runs,
    create_test_cycle,
    harness_mock,
    seed_dream_screen,
    seed_idle,
    seed_report_cycle,
    store_clock,
)
from tests.pdf_fixtures import text_pdf

_STRATEGY = "example-stock-trader"


class _SubmittingHarness:
    """Acts like a real harness: submits its output through the trial's MCP server."""

    harness_type = AgentHarnessType.CLAUDE_AGENT_SDK
    model = "test-model"
    effort = "low"
    credentials: Credentials | None = None

    def __init__(self, output: dict[str, Any]) -> None:
        self._output = output
        self._first_calls: tuple[str, ...] = ()
        # Calls its dream_validator subagent makes first, under its own identity.
        self._validator_calls: tuple[str, ...] = ()
        self.prompts: list[str] = []
        self.subagents: dict[str, SubagentSpec] = {}
        self.results: dict[str, Any] = {}
        self.validator_results: dict[str, Any] = {}

    async def run(
        self,
        prompt: str,
        mcp_config: McpConfig,
        *_: Any,
        subagents: Sequence[SubagentSpec] = (),
        **__: Any,
    ) -> AgentResult:
        self.prompts.append(prompt)
        self.subagents = {s.name: s for s in subagents}

        def connect(token: str) -> Client[Any]:
            return Client(
                StreamableHttpTransport(
                    mcp_config.trading_url, headers={"Authorization": f"Bearer {token}"}
                )
            )

        if self._validator_calls:
            async with connect(self.subagents["dream_validator"].mcp_token) as client:
                for tool in self._validator_calls:
                    self.validator_results[tool] = await client.call_tool(
                        tool, {}, raise_on_error=False
                    )
        async with connect(mcp_config.bearer_token) as client:
            for tool in self._first_calls:
                self.results[tool] = await client.call_tool(tool, {}, raise_on_error=False)
            await client.call_tool(SUBMIT_FN_NAME, {"output": self._output})
        return AgentResult(output="")

    async def aclose(self) -> None:
        pass


@pytest.fixture
def harness(monkeypatch: pytest.MonkeyPatch) -> _SubmittingHarness:
    submitting = _SubmittingHarness({})
    monkeypatch.setattr("evals.sandbox.trial.create_harness", lambda *a, **k: submitting)
    return submitting


async def _session_with_cycles(path: Path, count: int, **report: Any) -> str:
    """The session with *count* report cycles, the last asleep for two hours."""
    async with await TrackingStore.create(db_path=path) as store:
        await store.create_session("s1", _STRATEGY, "claude_agent_sdk", "m")
        cycle_id = [await seed_report_cycle(store, "s1", **report) for _ in range(count)][-1]
        await store.set_next_wake_at("s1", cycle_id, datetime.now(UTC) + timedelta(hours=2))
        return cycle_id


def _spec(store: Path, role: AgentRole, cycle_id: str, **fields: Any) -> TrialSpec:
    return TrialSpec(
        inputs=store.parent,
        role=role,
        session_id="s1",
        cycle_id=cycle_id,
        strategy=_STRATEGY,
        strategies=_strategies_dir(),
        trading_mode=TradingMode.LIVE,
        now=datetime.now(UTC),
        store=store,
        model=ArmModel(harness=AgentHarnessType.CLAUDE_AGENT_SDK, model="test-model", effort="low"),
        **fields,
    )


def test_trials_offer_the_tools_prod_offers(tmp_path: Path) -> None:
    settings = trial_settings(_spec(tmp_path / "s.db", AgentRole.OPTIMIZER, "c"))
    # Prod offers every role the provider's own web search; a trial must too.
    assert settings.disabled_tools == Settings(_env_file=None).disabled_tools
    assert settings.native_web_search


@pytest.mark.parametrize("mode", list(TradingMode))
def test_a_trials_kalshi_is_a_real_exchange_on_inert_keys(
    tmp_path: Path, mode: TradingMode
) -> None:
    """Simulated, it would answer the replayed agent from an empty account of its own."""
    spec = _spec(tmp_path / "s.db", AgentRole.OPTIMIZER, "c")
    settings = trial_settings(spec.model_copy(update={"trading_mode": mode}))
    assert settings.has_kalshi
    assert settings.kalshi_venue is not KalshiVenue.SIMULATED


def test_an_output_either_ran_or_skipped() -> None:
    with pytest.raises(ValueError, match="either ran"):
        TrialOutput()
    with pytest.raises(ValueError, match="either ran"):
        TrialOutput(run_id="r", skipped=Skip.NOT_DUE)


def test_an_output_from_another_commit_keeps_what_this_one_reads() -> None:
    outcome = TrialOutput.model_validate_json(
        '{"run_id": "r", "reported_elsewhere": {}}', extra="ignore"
    )

    assert outcome == TrialOutput(run_id="r")


def test_a_misspelt_output_field_is_refused() -> None:
    with pytest.raises(ValidationError, match="sign_in_dwon"):
        TrialOutput(run_id="r", sign_in_dwon="capped")  # type: ignore[call-arg]


async def test_screen_trial_runs_and_records_like_prod(
    tmp_path: Path, harness: _SubmittingHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("BUILD_SHA", "abc1234")
    store_path = tmp_path / "slice.db"
    cycle_id = await _session_with_cycles(store_path, 6)
    spec = _spec(store_path, AgentRole.DREAMER_SCREEN, cycle_id)
    harness._output = {"should_dream": True, "reason": "fills to grade"}
    async with await TrackingStore.create(db_path=store_path) as store:
        review = await gather_review(store, "s1", cycle_id, now=spec.now)
    assert review is not None
    expected = review.screen_prompt(load_strategy(_STRATEGY).strategy)

    outcome = await run_trial(spec)

    assert outcome.run_id is not None and outcome.error_type == ""
    assert harness.prompts == [expected]
    async with await TrackingStore.create(db_path=store_path) as store:
        run = await store.get_agent_run(outcome.run_id)
        screens = await store.get_session_dream_screens("s1")
    assert run is not None
    assert split_stored_prompt(run["prompt"])[1] == expected
    assert json.loads(run["result_json"] or "{}")["should_dream"] is True
    assert (run["harness"], run["model"], run["effort"]) == (
        "claude_agent_sdk",
        "test-model",
        "low",
    )
    assert run["build_sha"] == "abc1234"
    assert [s["approved"] for s in screens] == [True]


async def test_trial_tools_read_market_state_like_prod(
    tmp_path: Path, harness: _SubmittingHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The session trades stocks: its tools resolve market state through the real
    adapters (on inert credentials) instead of failing for want of a broker."""
    monkeypatch.delenv("ALPACA_API_KEY")
    monkeypatch.delenv("ALPACA_SECRET_KEY")
    store_path = tmp_path / "slice.db"
    cycle_id = await _session_with_cycles(store_path, 6)
    harness._first_calls = ("get_orders", "get_notes")
    harness._output = {"should_dream": False, "reason": "quiet"}

    outcome = await run_trial(_spec(store_path, AgentRole.DREAMER_SCREEN, cycle_id))

    assert outcome.run_id is not None
    assert [r.is_error for r in harness.results.values()] == [False, False]


async def test_screen_trial_reports_its_gate(tmp_path: Path, harness: _SubmittingHarness) -> None:
    store_path = tmp_path / "slice.db"
    too_few = await _session_with_cycles(store_path, 2)

    outcome = await run_trial(_spec(store_path, AgentRole.DREAMER_SCREEN, too_few))

    assert outcome.skipped is Skip.NOT_DUE and harness.prompts == []


async def test_screen_trial_reports_a_forced_review(
    tmp_path: Path, harness: _SubmittingHarness
) -> None:
    store_path = tmp_path / "slice.db"
    cycle_id = await _session_with_cycles(store_path, 6)
    async with await TrackingStore.create(db_path=store_path) as store:
        await seed_idle(store, "s1", cycle_id)

    outcome = await run_trial(_spec(store_path, AgentRole.DREAMER_SCREEN, cycle_id))

    assert outcome.skipped is Skip.FORCED_REVIEW and harness.prompts == []


@pytest.mark.parametrize("down", [None, "capped", "refused"])
async def test_a_trial_reports_its_sign_in_when_it_was_not_serving(
    tmp_path: Path, harness: _SubmittingHarness, down: str | None
) -> None:
    cred = Credential(token="sk-ant-a", label="a")
    credentials = Credentials(cred, provider="Claude")
    if down == "capped":
        await credentials.mark_rate_limited(cred)
    elif down == "refused":
        await credentials.mark_auth_rejected(cred, error="organization disabled access")
    harness.credentials = credentials
    store_path = tmp_path / "slice.db"
    cycle_id = await _session_with_cycles(store_path, 6)
    harness._output = {"should_dream": False, "reason": "quiet"}

    outcome = await run_trial(_spec(store_path, AgentRole.DREAMER_SCREEN, cycle_id))

    assert outcome.run_id is not None and outcome.sign_in_down == down


async def test_optimizer_trial_optimizes_the_cycles_watcher(
    tmp_path: Path, harness: _SubmittingHarness
) -> None:
    store_path = tmp_path / "slice.db"
    watcher = {"prompt": "Wake if NVDA < 100", "symbols": ["NVDA"], "baseline": "NVDA 104"}
    cycle_id = await _session_with_cycles(store_path, 1, watcher=watcher)

    outcome = await run_trial(_spec(store_path, AgentRole.OPTIMIZER, cycle_id))

    assert outcome.run_id is not None and outcome.error_type == ""
    assert harness.prompts[0].startswith("## Watcher prompt\nWake if NVDA < 100")


async def test_optimizer_trial_after_a_failed_cycle_uses_the_last_report(
    tmp_path: Path, harness: _SubmittingHarness
) -> None:
    """A restart mid-backoff resumes the last report's watcher under the failed cycle's id."""
    store_path = tmp_path / "slice.db"
    watcher = {"prompt": "Wake if MSFT < 400", "symbols": ["MSFT"], "baseline": "MSFT 412"}
    await _session_with_cycles(store_path, 1, watcher=watcher)
    async with await TrackingStore.create(db_path=store_path) as store:
        failed = await create_test_cycle(store, "s1")
        await store.complete_cycle(failed, CycleStatus.FAILED, error="boom")

    outcome = await run_trial(_spec(store_path, AgentRole.OPTIMIZER, failed))

    assert outcome.run_id is not None
    assert harness.prompts[0].startswith("## Watcher prompt\nWake if MSFT < 400")


async def test_optimizer_trial_skips_a_report_todays_schema_rejects(
    tmp_path: Path, harness: _SubmittingHarness
) -> None:
    store_path = tmp_path / "slice.db"
    cycle_id = await _session_with_cycles(store_path, 1, watcher={"prompt": "no baseline"})

    outcome = await run_trial(_spec(store_path, AgentRole.OPTIMIZER, cycle_id))

    assert outcome.skipped is Skip.NOT_DUE and harness.prompts == []


async def test_optimizer_trial_without_a_watcher_is_not_due(
    tmp_path: Path, harness: _SubmittingHarness
) -> None:
    store_path = tmp_path / "slice.db"
    cycle_id = await _session_with_cycles(store_path, 1)

    outcome = await run_trial(_spec(store_path, AgentRole.OPTIMIZER, cycle_id))

    assert outcome.skipped is Skip.NOT_DUE and harness.prompts == []


async def test_light_dream_trial_saves_memory_like_prod(
    tmp_path: Path, harness: _SubmittingHarness
) -> None:
    store_path = tmp_path / "slice.db"
    cycle_id = await _session_with_cycles(store_path, 2)
    harness._output = {"memory": "NVDA gaps fill by noon."}

    outcome = await run_trial(_spec(store_path, AgentRole.LIGHT_DREAMER, cycle_id))

    assert outcome.run_id is not None and outcome.error_type == ""
    async with await TrackingStore.create(db_path=store_path) as store:
        run = await store.get_agent_run(outcome.run_id)
        memory = await store.get_running_memory("s1")
    assert run is not None and run["cycle_id"] == cycle_id
    assert memory == "NVDA gaps fill by noon."


_REVIEW = {
    "assessment": "Entries sized well; exits late.",
    "learnings": [
        {"insight": "You trimmed NVDA after the close in 2 of 3 exits.", "evidence": "cycles 3, 5"}
    ],
}


async def _screened(path: Path, cycle_id: str, at: datetime, *, approved: bool = True) -> None:
    """Prod's screen of the cycle's sleep, started at *at*."""
    async with await TrackingStore.create(db_path=path) as store:
        with store_clock(at):
            await seed_dream_screen(
                store, "s1", cycle_id, approved=approved, reason="fills to grade"
            )


async def test_review_trial_reviews_on_the_screen_prod_recorded(
    tmp_path: Path, harness: _SubmittingHarness
) -> None:
    """The review's input is gathered as of its screen's start and stamped with its
    own, a day ago here, which is also the date its validator is told."""
    store_path = tmp_path / "slice.db"
    cycle_id = await _session_with_cycles(store_path, 6)
    spec = _spec(store_path, AgentRole.DREAMER, cycle_id)
    spec = spec.model_copy(update={"now": spec.now - timedelta(days=1)})
    screened_at = spec.now - timedelta(hours=6)
    async with await TrackingStore.create(db_path=store_path) as store:
        await backdate_runs(store, "s1", spec.now - timedelta(days=2))
    await _screened(store_path, cycle_id, screened_at)
    async with await TrackingStore.create(db_path=store_path) as store:
        review = await gather_review(store, "s1", cycle_id, now=screened_at)
        later = await gather_review(store, "s1", cycle_id, now=spec.now)
    assert review is not None and later is not None
    mandate = load_strategy(_STRATEGY).strategy
    expected = review.review_prompt(mandate, "fills to grade", now=spec.now)
    assert expected != later.review_prompt(mandate, "fills to grade", now=spec.now)
    harness._output = _REVIEW

    outcome = await run_trial(spec)

    assert outcome.run_id is not None and outcome.error_type == ""
    # The rest of the sleep, less the buffer before the wake: 26 hours here.
    assert outcome.timeout_seconds == pytest.approx(26 * 3600 - 60, abs=5)
    assert harness.prompts == [expected]
    assert harness.subagents["dream_validator"].prompt.startswith(
        f"Current date: {spec.now.strftime(DATETIME_FORMAT_FULL)}\n"
    )
    async with await TrackingStore.create(db_path=store_path) as store:
        run = await store.get_agent_run(outcome.run_id)
        saved = await store.get_latest_completed_dream("s1")
    assert run is not None and split_stored_prompt(run["prompt"])[1] == expected
    assert saved is not None
    assert (saved["id"], saved["reason"], saved["assessment"]) == (
        outcome.run_id,
        "fills to grade",
        "Entries sized well; exits late.",
    )


async def test_review_trial_runs_a_review_the_gate_forced(
    tmp_path: Path, harness: _SubmittingHarness
) -> None:
    store_path = tmp_path / "slice.db"
    cycle_id = await _session_with_cycles(store_path, 6)
    async with await TrackingStore.create(db_path=store_path) as store:
        await seed_idle(store, "s1", cycle_id)
    harness._output = _REVIEW

    outcome = await run_trial(_spec(store_path, AgentRole.DREAMER, cycle_id))

    assert outcome.run_id is not None and outcome.error_type == ""
    [prompt] = harness.prompts
    assert "Automatic review: no fills in 20.0 days" in prompt
    assert "screening agent" not in prompt


async def test_review_trial_serves_its_validator_from_the_same_store(
    tmp_path: Path, harness: _SubmittingHarness
) -> None:
    """The validator subagent reads the trial's store under an identity of its own."""
    store_path = tmp_path / "slice.db"
    cycle_id = await _session_with_cycles(store_path, 6, summary="Bought 20 NVDA at 104.10.")
    await _screened(store_path, cycle_id, datetime.now(UTC))
    harness._validator_calls = ("get_cycle_history",)
    harness._output = _REVIEW

    outcome = await run_trial(_spec(store_path, AgentRole.DREAMER, cycle_id))

    assert outcome.run_id is not None
    history = harness.validator_results["get_cycle_history"]
    assert not history.is_error and "Bought 20 NVDA at 104.10." in str(history.content)
    async with await TrackingStore.create(db_path=store_path) as store:
        calls = await store.get_tool_calls(cycle_id, role=AgentRole.DREAMER)
    assert ("get_cycle_history", "dream_validator") in {
        (call.tool_name, call.subagent_name) for call in calls
    }


@pytest.mark.parametrize(
    ("approved", "sleep"),
    [(False, timedelta(hours=2)), (True, timedelta(minutes=15))],
    ids=["screen declined", "too little sleep left"],
)
async def test_review_trial_reports_what_kept_prod_from_reviewing(
    tmp_path: Path, harness: _SubmittingHarness, approved: bool, sleep: timedelta
) -> None:
    store_path = tmp_path / "slice.db"
    cycle_id = await _session_with_cycles(store_path, 6)
    await _screened(store_path, cycle_id, datetime.now(UTC), approved=approved)
    async with await TrackingStore.create(db_path=store_path) as store:
        await store.set_next_wake_at("s1", cycle_id, datetime.now(UTC) + sleep)

    outcome = await run_trial(_spec(store_path, AgentRole.DREAMER, cycle_id))

    assert outcome.skipped is Skip.NOT_DUE and harness.prompts == []


async def test_a_trial_handed_an_api_key_bills_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """As the product does: no sign-in is built, and every Claude run bills the key."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api-a")
    submitting = _SubmittingHarness({"should_dream": False, "reason": "quiet"})
    built: dict[str, Any] = {}

    def create(*_: Any, **kwargs: Any) -> _SubmittingHarness:
        built.update(kwargs)
        return submitting

    monkeypatch.setattr("evals.sandbox.trial.create_harness", create)
    store_path = tmp_path / "slice.db"
    cycle_id = await _session_with_cycles(store_path, 6)

    outcome = await run_trial(_spec(store_path, AgentRole.DREAMER_SCREEN, cycle_id))

    assert outcome.run_id is not None and outcome.sign_in_down is None
    assert built["claude_api_key"].get_secret_value() == "sk-ant-api-a"
    assert AgentHarnessType.CLAUDE_AGENT_SDK not in built["credentials"]


def test_a_child_refuses_code_from_another_checkout(tmp_path: Path) -> None:
    require_checkout(PROJECT_ROOT)
    with pytest.raises(SystemExit, match=f"printer imported from .*, not {tmp_path}"):
        require_checkout(tmp_path)


# ── Summarize ────────────────────────────────────────────────────────────


def _summarizer(monkeypatch: pytest.MonkeyPatch, reply: str | Exception) -> AsyncMock:
    """The trial's harness: answers every completion with *reply*, or raises it."""
    harness = harness_mock(AgentHarnessType.CUSTOM_OPENAI, model="gpt-test", effort="low")
    if isinstance(reply, Exception):
        harness.complete.side_effect = reply
    else:
        harness.complete.return_value = CompletionResult(
            text=reply, metadata={"input_tokens": "1200"}
        )
    monkeypatch.setattr("evals.sandbox.trial.create_harness", lambda *a, **k: harness)
    return harness


def _prompts(harness: AsyncMock) -> list[str]:
    return [call.args[0] for call in harness.complete.await_args_list]


def _summarize_spec(tmp_path: Path, document: bytes) -> TrialSpec:
    inputs = tmp_path / "bundle"
    inputs.mkdir()
    (inputs / DOCUMENT_FILE).write_bytes(document)
    (inputs / FETCH_FILE).write_text(
        FetchRequest(url="https://example.com/q3.pdf", query="Q3 revenue?").model_dump_json()
    )
    return _spec(inputs / "slice.db", AgentRole.SUMMARIZE, "c")


async def _summary_run(spec: TrialSpec, run_id: str | None) -> dict[str, Any]:
    assert run_id is not None
    async with await TrackingStore.create(db_path=spec.store) as store:
        run = await store.get_agent_run(run_id)
    assert run is not None
    return dict(run)


async def test_summarize_trial_reads_the_pdf_and_answers_like_prod(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    summarizer = _summarizer(
        monkeypatch, 'VERDICT: relevant\nRevenue was $82.9B ("revenue of $82.9B").'
    )
    spec = _summarize_spec(tmp_path, text_pdf("Q3 revenue of $82.9B, up 18%."))

    outcome = await run_trial(spec)

    run = await _summary_run(spec, outcome.run_id)
    [prompt] = _prompts(summarizer)
    assert "<query>\nQ3 revenue?\n</query>" in prompt
    assert "Q3 revenue of $82.9B, up 18%." in prompt
    assert split_stored_prompt(run["prompt"]) == ("", prompt)
    result = json.loads(run["result_json"])
    assert "Q3 revenue of $82.9B, up 18%." in result["document"]
    assert result["answer"] == 'Revenue was $82.9B ("revenue of $82.9B").'
    assert (run["status"], run["input_tokens"], run["model"]) == ("completed", 1200, "gpt-test")


async def test_summarize_trial_records_what_the_agent_gets_without_a_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _summarizer(monkeypatch, "VERDICT: blocked\nA consent wall.")
    spec = _summarize_spec(tmp_path, text_pdf("Q3 revenue of $82.9B."))

    outcome = await run_trial(spec)

    result = json.loads((await _summary_run(spec, outcome.run_id))["result_json"])
    assert result["answer"] == "[No summary: the agent gets the page's full text instead.]"


async def test_summarize_trial_on_an_unreadable_pdf_records_the_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    summarizer = _summarizer(monkeypatch, "VERDICT: relevant\nunused")
    spec = _summarize_spec(tmp_path, b"%PDF-1.4 truncated")

    outcome = await run_trial(spec)

    result = json.loads((await _summary_run(spec, outcome.run_id))["result_json"])
    assert _prompts(summarizer) == []
    assert result["document"] == ""
    assert result["answer"].startswith("[fetch_webpage failed instead of answering: Failed to")


async def test_summarize_trial_records_a_failed_completion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _summarizer(monkeypatch, RuntimeError("stream dropped"))
    spec = _summarize_spec(tmp_path, text_pdf("Q3 revenue of $82.9B."))

    outcome = await run_trial(spec)

    run = await _summary_run(spec, outcome.run_id)
    assert (run["status"], run["error"], run["result_json"]) == ("failed", "stream dropped", None)

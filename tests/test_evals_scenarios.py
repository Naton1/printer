"""Capturing prod role runs as replay scenarios, from a fixture prod DB."""

import contextlib
import json
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from curl_cffi.requests import exceptions as ce

from evals.checkouts import git
from evals.sandbox.spec import DOCUMENT_FILE, FETCH_FILE, FetchRequest
from evals.scenarios import (
    CaptureResult,
    ProdModel,
    capture_fetch,
    capture_run,
    load_suite,
    select_fetches,
    select_runs,
    sha256,
)
from printer.core.strategy import resolve_strategy_path
from printer.mcp.tools.research.web_fetch import summarize_label
from printer.support.types import AgentRole, TradingMode
from printer.support.utils import format_stored_prompt, split_stored_prompt
from printer.tracking.models import TRADING_MODE_SNAPSHOT_KEY
from printer.tracking.store import TrackingStore
from tests.cycle_fixtures import NOW, SESSION_ID
from tests.helpers import (
    commit_files,
    init_git_repo,
    record_agent_run,
    store_clock,
)
from tests.pdf_fixtures import text_pdf
from tests.role_fixtures import STRATEGY, build_role_session

RUN = "screen-at-now"
PROMPT = format_stored_prompt("Screen system prompt.", "Screen user prompt.\nCycle 7.")
ROLE = AgentRole.DREAMER_SCREEN
MANDATE = f"strategies/{STRATEGY}.yml"


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A repo whose one commit holds the fixture session's strategy."""
    root = tmp_path / "repo"
    source = resolve_strategy_path(STRATEGY)
    init_git_repo(root, monkeypatch, {MANDATE: source.read_text()})
    return root


async def _cycle_at(store: TrackingStore, at: datetime, mode: TradingMode) -> None:
    with store_clock(at):
        await store.create_cycle(
            harness="claude_agent_sdk",
            model="m",
            agent_role=AgentRole.AGENT,
            config_snapshot={TRADING_MODE_SNAPSHOT_KEY: mode},
            session_id=SESSION_ID,
        )


async def _prod(
    path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    build_sha: str = "",
    mode: TradingMode | None = TradingMode.LIVE,
    role: AgentRole = ROLE,
) -> Path:
    """The role fixture session in *mode*, plus a run of *role* at NOW (recorded
    under *build_sha*)."""
    cycle_id = await build_role_session(path, monkeypatch)
    if mode is not None:
        async with await TrackingStore.create(db_path=path) as store:
            await _cycle_at(store, NOW - timedelta(minutes=5), mode)
    async with await TrackingStore.create(db_path=path, build_sha=build_sha) as store:
        await record_agent_run(
            store,
            run_id=RUN,
            agent_type=role,
            session_id=SESSION_ID,
            cycle_id=cycle_id,
            started_at=NOW,
            ended_at=NOW + timedelta(seconds=9),
            duration_ms=9000,
            status="skipped",
            prompt=PROMPT,
            result_json='{"should_dream": false, "reason": "quiet"}',
        )
    return path


def _head(repo: Path) -> str:
    return git(repo, "rev-parse", "HEAD").strip()


@pytest.fixture
async def prod(tmp_path: Path, repo: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The fixture prod DB, its screen run recorded under the repo's one build."""
    return await _prod(tmp_path / "prod.db", monkeypatch, build_sha=_head(repo))


async def _capture(prod: Path, repo: Path, root: Path, role: AgentRole = ROLE) -> CaptureResult:
    async with await TrackingStore.open_read_only(prod) as store:
        [run] = await select_runs(store, role, NOW - timedelta(days=1), NOW + timedelta(days=1))
        return await capture_run(run, role=role, store=store, db=prod, repo=repo, root=root)


async def test_a_captured_run_bundles_its_inputs_and_prods_reference(
    prod: Path, repo: Path, tmp_path: Path
) -> None:
    root = tmp_path / "scenarios"

    assert await _capture(prod, repo, root) is CaptureResult.CAPTURED
    assert await _capture(prod, repo, root) is CaptureResult.ALREADY_CAPTURED

    [bundle] = load_suite(root, ROLE)
    scenario = bundle.scenario
    assert bundle.root == root / "dreamer_screen" / RUN
    assert (scenario.role, scenario.run_id, scenario.session_id) == (ROLE, RUN, SESSION_ID)
    assert (scenario.as_of, scenario.capture, scenario.trading_mode) == (
        NOW,
        _head(repo),
        TradingMode.LIVE,
    )
    assert scenario.prod_status == "skipped" and scenario.event_cycles == 20
    # The fixture run recorded no model; prod runs have since m0090.
    assert scenario.prod_model is None
    assert scenario.unrecorded_orders == 0
    assert scenario.user_sha256 == sha256("Screen user prompt.\nCycle 7.")
    assert scenario.system_sha256 == sha256("Screen system prompt.")
    assert bundle.prompt.read_bytes() == PROMPT.encode()
    assert (bundle.strategies / f"{STRATEGY}.yml").exists()

    unpacked = tmp_path / "slice.db"
    bundle.unpack_slice(unpacked)
    async with await TrackingStore.create(db_path=unpacked) as store:
        assert await store.get_agent_run(RUN) is None
        assert await store.get_session(SESSION_ID) is not None
    assert sorted(p.name for p in (root / "dreamer_screen").iterdir()) == [RUN]


@pytest.mark.parametrize(("role", "kept"), [(AgentRole.DREAMER_SCREEN, 2), (AgentRole.DREAMER, 7)])
async def test_a_review_scenario_keeps_every_cycles_transcript(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, role: AgentRole, kept: int
) -> None:
    """A review reads any cycle of its session; the other roles only the latest.
    The fixture's newest cycle has no transcript."""
    monkeypatch.setattr("evals.scenarios.EVENT_CYCLES", 3)
    prod = await _prod(tmp_path / "prod.db", monkeypatch, build_sha=_head(repo), role=role)

    assert await _capture(prod, repo, tmp_path / "s", role) is CaptureResult.CAPTURED

    [bundle] = load_suite(tmp_path / "s", role)
    bundle.unpack_slice(tmp_path / "slice.db")
    with contextlib.closing(sqlite3.connect(tmp_path / "slice.db")) as conn:
        (transcripts,) = conn.execute("SELECT COUNT(DISTINCT run_id) FROM cycle_events").fetchone()
    assert transcripts == kept


async def test_a_scenario_bundles_the_strategies_of_the_build_that_ran_it(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mandate = (repo / MANDATE).read_text() + "# As the build that ran had it.\n"
    recorded = commit_files(repo, {MANDATE: mandate})
    commit_files(repo, {MANDATE: "later\n"})
    prod = await _prod(tmp_path / "prod.db", monkeypatch, build_sha=recorded)

    assert await _capture(prod, repo, tmp_path / "s") is CaptureResult.CAPTURED

    [bundle] = load_suite(tmp_path / "s", ROLE)
    assert bundle.scenario.capture == recorded
    assert (bundle.strategies / f"{STRATEGY}.yml").read_text() == mandate


async def test_a_run_without_a_recorded_build_is_left_out(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prod = await _prod(tmp_path / "prod.db", monkeypatch)

    assert await _capture(prod, repo, tmp_path / "s") is CaptureResult.NO_BUILD
    assert load_suite(tmp_path / "s", ROLE) == []


async def test_the_trading_mode_is_the_latest_recorded_by_then(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "prod.db"
    async with await TrackingStore.create(db_path=db) as store:
        await store.create_session(SESSION_ID, STRATEGY, "claude_agent_sdk", "m")
        for hours, mode in (
            (-3, TradingMode.PAPER),
            (-2, TradingMode.LIVE),
            (1, TradingMode.PAPER),
        ):
            await _cycle_at(store, NOW + timedelta(hours=hours), mode)

    async with await TrackingStore.open_read_only(db) as store:
        assert await store.get_trading_mode_at(SESSION_ID, NOW) is TradingMode.LIVE
        assert await store.get_trading_mode_at(SESSION_ID, NOW - timedelta(hours=4)) is None


async def test_a_session_without_a_recorded_mode_is_not_captured(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prod = await _prod(tmp_path / "prod.db", monkeypatch, build_sha=_head(repo), mode=None)

    with pytest.raises(ValueError, match="recorded no trading mode"):
        await _capture(prod, repo, tmp_path / "s")


async def test_selection_spreads_each_session_then_takes_sessions_in_turn(
    tmp_path: Path,
) -> None:
    db = tmp_path / "prod.db"
    async with await TrackingStore.create(db_path=db) as store:
        for session in ("a", "b"):
            await store.create_session(session, STRATEGY, "claude_agent_sdk", "m")
        runs = [(f"a{i}", "a", i, "skipped") for i in range(5)] + [("b", "b", 2.5, "failed")]
        for run_id, session, hour, status in runs:
            await record_agent_run(
                store,
                run_id=run_id,
                agent_type=ROLE,
                session_id=session,
                cycle_id="c",
                started_at=NOW + timedelta(hours=hour),
                ended_at=NOW + timedelta(hours=hour, minutes=1),
                duration_ms=1,
                status=status,
            )
        await record_agent_run(
            store,
            run_id="light",
            agent_type=AgentRole.LIGHT_DREAMER,
            session_id="a",
            cycle_id="c",
            started_at=NOW,
            ended_at=NOW,
            duration_ms=1,
            status="completed",
        )

    async with await TrackingStore.open_read_only(db) as store:

        async def ids(**limits: int) -> list[str]:
            window = (NOW, NOW + timedelta(hours=4))
            return [r.run_id for r in await select_runs(store, ROLE, *window, **limits)]

        assert await ids() == ["a0", "a1", "a2", "b", "a3"]
        assert await ids(per_session=2) == ["a0", "a2", "b"]
        assert await ids(per_session=2, limit=2) == ["a0", "b"]


@pytest.mark.parametrize("harness", ["custom_openai", "acme_harness"])
async def test_a_scenario_keeps_the_model_prod_ran_it_on(
    prod: Path, repo: Path, tmp_path: Path, harness: str
) -> None:
    """Verbatim, including a harness this version doesn't have."""
    with contextlib.closing(sqlite3.connect(prod)) as conn:
        conn.execute(
            "UPDATE agent_runs SET harness = ?, model = 'gpt-6-luna', effort = 'low' WHERE id = ?",
            (harness, RUN),
        )
        conn.commit()

    assert await _capture(prod, repo, tmp_path / "s") is CaptureResult.CAPTURED

    [bundle] = load_suite(tmp_path / "s", ROLE)
    assert bundle.scenario.prod_model == ProdModel(
        harness=harness, model="gpt-6-luna", effort="low"
    )


# ── Summarize scenarios ──────────────────────────────────────────────────

FETCH_PDF = "https://example.com/files/q3-results.PDF"


async def _prod_fetches(
    path: Path,
    calls: list[tuple[str, str, dict[str, str], float]],
    *,
    build_sha: str = "",
) -> Path:
    """A session whose agent run fetched each ``(summary run id, answered query,
    fetch_webpage args, hours after NOW)``, its summarizer's run starting just before."""
    async with await TrackingStore.create(db_path=path, build_sha=build_sha) as store:
        await store.create_session(SESSION_ID, STRATEGY, "claude_agent_sdk", "m")
        await _cycle_at(store, NOW - timedelta(minutes=5), TradingMode.LIVE)
        for run_id, query, args, hours in calls:
            at = NOW + timedelta(hours=hours)
            await record_agent_run(
                store,
                run_id=run_id,
                agent_type=AgentRole.SUMMARIZE,
                session_id=SESSION_ID,
                cycle_id="c",
                started_at=at,
                ended_at=at + timedelta(seconds=5),
                duration_ms=5000,
                status="completed",
                prompt=f"{summarize_label(query)}5000 chars)",
                parent_run_id="agent-run",
            )
            with store_clock(at + timedelta(seconds=6)):
                await store.log_tool_call(
                    "c", "fetch_webpage", json.dumps(args), 6000, run_id="agent-run"
                )
    return path


async def test_fetch_selection_keeps_each_pdfs_first_answered_query(tmp_path: Path) -> None:
    long_query = "Q3 revenue by segment, " * 10
    db = await _prod_fetches(
        tmp_path / "prod.db",
        [
            ("pdf", "Q3 revenue?", {"url": FETCH_PDF, "query": "Q3 revenue?"}, 0),
            ("html", "Guidance?", {"url": "https://example.com/news", "query": "Guidance?"}, 1),
            ("again", "Margins?", {"url": FETCH_PDF, "query": "Margins?"}, 2),
            ("long", long_query, {"url": "https://example.com/b.pdf", "query": long_query}, 3),
        ],
    )

    async with await TrackingStore.open_read_only(db) as store:
        fetches = await select_fetches(store, NOW - timedelta(hours=1), NOW + timedelta(hours=4))

    assert [(f.run.run_id, f.request.url) for f in fetches] == [
        ("pdf", FETCH_PDF),
        ("long", "https://example.com/b.pdf"),
    ]
    # A run takes the call its prompt names, not an earlier one of its caller's.
    assert fetches[1].request == FetchRequest(url="https://example.com/b.pdf", query=long_query)
    assert fetches[0].run.strategy == STRATEGY


class _Server:
    """Serves one response to every GET, or raises."""

    def __init__(self, status: int = 200, content_type: str = "", body: bytes = b"") -> None:
        self._response = SimpleNamespace(
            status_code=status, headers={"content-type": content_type}, content=body
        )

    async def get(self, url: str) -> SimpleNamespace:
        if self._response.status_code == 0:
            raise ce.ConnectionError("refused")
        return self._response


async def _capture_fetch(db: Path, server: _Server, repo: Path, root: Path) -> CaptureResult:
    async with await TrackingStore.open_read_only(db) as store:
        [fetch] = await select_fetches(store, NOW - timedelta(hours=1), NOW + timedelta(hours=1))
        return await capture_fetch(fetch, store=store, http=server, repo=repo, root=root)


async def test_a_captured_fetch_bundles_its_pdf_and_query(repo: Path, tmp_path: Path) -> None:
    db = await _prod_fetches(
        tmp_path / "prod.db",
        [("pdf", "Q3 revenue?", {"url": FETCH_PDF, "query": "Q3 revenue?"}, 0)],
        build_sha=_head(repo),
    )
    root = tmp_path / "scenarios"
    server = _Server(content_type="application/octet-stream", body=text_pdf("Revenue rose."))

    assert await _capture_fetch(db, server, repo, root) is CaptureResult.CAPTURED
    assert await _capture_fetch(db, server, repo, root) is CaptureResult.ALREADY_CAPTURED

    [bundle] = load_suite(root, AgentRole.SUMMARIZE)
    scenario = bundle.scenario
    assert (scenario.run_id, scenario.as_of, scenario.capture) == ("pdf", NOW, _head(repo))
    assert (scenario.trading_mode, scenario.prod_status) == (TradingMode.LIVE, "completed")
    assert (bundle.root / DOCUMENT_FILE).read_bytes() == text_pdf("Revenue rose.")
    assert FetchRequest.model_validate_json((bundle.root / FETCH_FILE).read_text()) == (
        FetchRequest(url=FETCH_PDF, query="Q3 revenue?")
    )
    system, situation = split_stored_prompt(bundle.prompt.read_text())
    assert system == "" and f"URL: {FETCH_PDF}\nQuery: Q3 revenue?" in situation
    assert (bundle.strategies / f"{STRATEGY}.yml").exists()
    unpacked = tmp_path / "slice.db"
    bundle.unpack_slice(unpacked)
    async with await TrackingStore.create(db_path=unpacked) as store:
        assert await store.get_agent_run("pdf") is None


@pytest.mark.parametrize(
    ("server", "result"),
    [
        (_Server(status=0), CaptureResult.NOT_SERVED),
        (_Server(status=404, content_type="text/html", body=b"gone"), CaptureResult.NOT_SERVED),
        (_Server(content_type="text/html", body=b"<p>moved</p>"), CaptureResult.NOT_A_PDF),
        (_Server(content_type="video/mp4", body=b"\x00\x01"), CaptureResult.NOT_A_PDF),
    ],
)
async def test_a_pdf_no_longer_served_is_not_captured(
    repo: Path, tmp_path: Path, server: _Server, result: CaptureResult
) -> None:
    db = await _prod_fetches(
        tmp_path / "prod.db",
        [("pdf", "Q3 revenue?", {"url": FETCH_PDF, "query": "Q3 revenue?"}, 0)],
        build_sha=_head(repo),
    )
    root = tmp_path / "scenarios"

    assert await _capture_fetch(db, server, repo, root) is result
    assert load_suite(root, AgentRole.SUMMARIZE) == []


async def test_a_url_the_fetch_guard_refuses_is_not_fetched(repo: Path, tmp_path: Path) -> None:
    internal = "http://169.254.169.254/latest/report.pdf"
    db = await _prod_fetches(
        tmp_path / "prod.db",
        [("pdf", "Q3 revenue?", {"url": internal, "query": "Q3 revenue?"}, 0)],
        build_sha=_head(repo),
    )
    server = _Server(content_type="application/pdf", body=text_pdf("Revenue rose."))

    assert await _capture_fetch(db, server, repo, tmp_path / "s") is CaptureResult.NOT_SERVED

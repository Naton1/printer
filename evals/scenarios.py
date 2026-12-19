"""Replay scenarios: one prod role run's inputs, frozen as they stood when it started.

A bundle holds the session's slice at the run's start, the strategies tree the
run's code read, and the prod run as a reference: its stored prompt (the
checksum every trial's re-gathered prompt is compared with) and its outcome.
Capture selects runs on their inputs alone, whatever their status, and keeps
every one: whether an arm reproduces a scenario is a fact of each trial.

A summarize scenario is a fetch_webpage query on a PDF instead: the document
as it is served at capture, the query, and an empty store for the trial's run.
Prod stores no summarizer prompt, so there is none to reproduce.
"""

import asyncio
import gzip
import hashlib
import itertools
import json
import shutil
import tarfile
import urllib.parse
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, NamedTuple, Self

from curl_cffi.requests import AsyncSession
from curl_cffi.requests import exceptions as ce
from fastmcp.exceptions import ToolError
from pydantic import BaseModel, ConfigDict

from evals.checkouts import git
from evals.sandbox.spec import DOCUMENT_FILE, FETCH_FILE, ArmModel, FetchRequest, TrialSpec
from printer.mcp.tools.research.url_guard import validate_fetch_url
from printer.mcp.tools.research.web_fetch import summarize_label
from printer.support.documents import detect_kind
from printer.support.types import AgentRole, TradingMode
from printer.support.utils import ensure_utc, format_stored_prompt, split_stored_prompt
from printer.tracking.models import ToolCallRecord
from printer.tracking.slice import SliceSpec, build_session_slice
from printer.tracking.store import TrackingStore

# Cycles whose transcripts a slice keeps: a light dream's 6 with margin (one
# catching up from further back than this fails the prompt match). A review
# reads any cycle of its session, so its slice keeps them all.
EVENT_CYCLES = 20
_MANIFEST = "scenario.json"
_COPY_CHUNK = 1 << 20


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


class ProdModel(BaseModel):
    """The model a prod run recorded, its harness as stored: one this version
    doesn't have still reads."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    harness: str
    model: str
    effort: str

    def ran_on(self, arm: ArmModel) -> bool:
        """Whether *arm* runs the model this run ran on."""
        return (self.harness, self.model, self.effort) == (arm.harness, arm.model, arm.effort)


class Scenario(BaseModel):
    """One prod role run to replay: its inputs, and what prod made of them."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    role: AgentRole
    # The replayed prod run, which names the scenario.
    run_id: str
    session_id: str
    strategy: str
    cycle_id: str
    # The run's start: the slice's instant and every trial's ``now``.
    as_of: datetime
    # The build that ran it.
    capture: str
    trading_mode: TradingMode
    event_cycles: int
    # What prod ran and produced: references, never an arm.
    # The model prod ran it on, when prod recorded it.
    prod_model: ProdModel | None
    prod_status: str
    prod_result_json: str | None
    user_sha256: str
    system_sha256: str
    # Orders the slice had no recorded state for at the instant and rewound by
    # heuristic (0 means every order is exact); None if captured before counted.
    unrecorded_orders: int | None = None

    def trial_spec(
        self, *, store: Path, strategies: Path, model: ArmModel, inputs: Path
    ) -> TrialSpec:
        """A trial of this scenario on *store*, a copy of its slice, reading the
        rest of its input from its bundle at *inputs*."""
        return TrialSpec(
            role=self.role,
            session_id=self.session_id,
            cycle_id=self.cycle_id,
            strategy=self.strategy,
            strategies=strategies,
            trading_mode=self.trading_mode,
            now=self.as_of,
            store=store,
            model=model,
            inputs=inputs,
        )


@dataclass(frozen=True, slots=True)
class Bundle:
    """A scenario and the directory holding its files."""

    root: Path
    scenario: Scenario

    @classmethod
    def load(cls, root: Path) -> Self:
        return cls(root, Scenario.model_validate_json((root / _MANIFEST).read_text()))

    @property
    def prompt(self) -> Path:
        """The prod run's stored prompt, verbatim."""
        return self.root / "prompt.txt"

    @property
    def slice_gz(self) -> Path:
        return self.root / "slice.db.gz"

    @property
    def strategies(self) -> Path:
        return self.root / "strategies"

    def write_manifest(self) -> None:
        (self.root / _MANIFEST).write_text(self.scenario.model_dump_json(indent=1))

    def pack_slice(self, source: Path) -> None:
        """Store the slice at *source*, compressed."""
        with source.open("rb") as raw, gzip.open(self.slice_gz, "wb", compresslevel=6) as out:
            shutil.copyfileobj(raw, out, _COPY_CHUNK)

    def unpack_slice(self, dest: Path) -> None:
        """Decompress the slice to *dest*, which must not exist."""
        with gzip.open(self.slice_gz, "rb") as packed, dest.open("xb") as out:
            shutil.copyfileobj(packed, out, _COPY_CHUNK)


def _bundle_root(root: Path, role: AgentRole, run_id: str) -> Path:
    return root / role.value / run_id


def load_suite(root: Path, role: AgentRole) -> list[Bundle]:
    """The captured scenarios of *role* under *root*, oldest run first."""
    suite = root / role.value
    if not suite.is_dir():
        return []
    bundles = [
        Bundle.load(p)
        for p in suite.iterdir()
        if not p.name.startswith(".") and (p / _MANIFEST).exists()
    ]
    return sorted(bundles, key=lambda b: b.scenario.as_of)


class CaptureResult(StrEnum):
    CAPTURED = "captured"
    ALREADY_CAPTURED = "already captured"
    NO_PROMPT = "no stored prompt"
    NO_BUILD = "no recorded build"
    NOT_SERVED = "not served now"
    NOT_A_PDF = "not a PDF now"


class ProdRun(NamedTuple):
    run_id: str
    session_id: str
    strategy: str
    cycle_id: str
    started_at: datetime
    status: str
    result_json: str | None
    prompt: str | None
    build_sha: str | None
    model: ProdModel | None


def _spread[T](items: Sequence[T], cap: int | None) -> list[T]:
    """At most *cap* of *items*, evenly spaced."""
    if cap is None or len(items) <= cap:
        return list(items)
    return [items[i * len(items) // cap] for i in range(cap)]


def _in_turn[T](
    by_session: Mapping[str, Sequence[T]], per_session: int | None, limit: int | None
) -> list[T]:
    """Each session's items spread evenly up to *per_session*, then sessions in
    turn up to *limit*."""
    groups = [_spread(items, per_session) for _, items in sorted(by_session.items())]
    in_turn = [item for layer in itertools.zip_longest(*groups) for item in layer]
    return [item for item in in_turn if item is not None][:limit]


async def _runs_started(
    store: TrackingStore, role: AgentRole, since: datetime, until: datetime
) -> list[tuple[ProdRun, str | None]]:
    """*role*'s prod runs of a cycle started in ``[since, until)``, oldest first,
    each with the run that started it."""
    strategies: dict[str, str] = {}
    runs: list[tuple[ProdRun, str | None]] = []
    for row in await store.list_agent_runs_started(role, since, until):
        session_id, cycle_id, started_at = row["session_id"], row["cycle_id"], row["started_at"]
        if session_id is None or cycle_id is None or started_at is None:
            continue
        if session_id not in strategies:
            session = await store.get_session(session_id)
            if session is None:
                msg = f"Run {row['id']} names missing session {session_id}"
                raise ValueError(msg)
            strategies[session_id] = session.strategy_name
        run = ProdRun(
            run_id=row["id"],
            session_id=session_id,
            strategy=strategies[session_id],
            cycle_id=cycle_id,
            started_at=ensure_utc(started_at),
            status=row["status"],
            result_json=row["result_json"],
            prompt=row["prompt"],
            build_sha=row["build_sha"],
            model=(
                ProdModel(harness=row["harness"], model=row["model"], effort=row["effort"])
                if row["harness"] and row["model"] and row["effort"]
                else None
            ),
        )
        runs.append((run, row["parent_run_id"]))
    return runs


async def select_runs(
    store: TrackingStore,
    role: AgentRole,
    since: datetime,
    until: datetime,
    *,
    per_session: int | None = None,
    limit: int | None = None,
) -> list[ProdRun]:
    """*role*'s prod runs of a cycle started in ``[since, until)``, oldest
    first: each session's spread evenly up to *per_session*, then sessions in
    turn up to *limit*."""
    by_session: dict[str, list[ProdRun]] = defaultdict(list)
    for run, _ in await _runs_started(store, role, since, until):
        by_session[run.session_id].append(run)
    return sorted(_in_turn(by_session, per_session, limit), key=lambda r: r.started_at)


def _stage(root: Path, role: AgentRole, run_id: str, build_sha: str, repo: Path) -> Path:
    """An empty staging directory for *run_id*'s bundle, holding the strategies
    tree of *build_sha* in *repo*."""
    staged_root = root / role.value / f".{run_id}.partial"
    if staged_root.exists():
        shutil.rmtree(staged_root)
    staged_root.mkdir(parents=True)
    archive = staged_root / "strategies.tar"
    git(repo, "archive", "--format=tar", "-o", str(archive), build_sha, "strategies")
    with tarfile.open(archive) as tar:
        tar.extractall(staged_root, filter="data")
    archive.unlink()
    return staged_root


def _captured(run: ProdRun, role: AgentRole, root: Path) -> bool:
    return (_bundle_root(root, role, run.run_id) / _MANIFEST).exists()


async def _trading_mode(store: TrackingStore, run: ProdRun) -> TradingMode:
    trading_mode = await store.get_trading_mode_at(run.session_id, run.started_at)
    if trading_mode is None:
        msg = f"Session {run.session_id} recorded no trading mode by {run.started_at}"
        raise ValueError(msg)
    return trading_mode


async def _publish(staged: Bundle, slice_path: Path, prompt: str, root: Path) -> None:
    """Pack *staged*'s slice from *slice_path*, write its prompt and manifest, and
    move it into place under *root*."""
    await asyncio.to_thread(staged.pack_slice, slice_path)
    slice_path.unlink()
    staged.prompt.write_bytes(prompt.encode())
    staged.write_manifest()
    staged.root.rename(_bundle_root(root, staged.scenario.role, staged.scenario.run_id))


async def capture_run(
    run: ProdRun,
    *,
    role: AgentRole,
    store: TrackingStore,
    db: Path,
    repo: Path,
    root: Path,
) -> CaptureResult:
    """Bundle *run* as a scenario under ``root/<role>/<run id>``. *store* reads
    *db*; *repo* holds the build the run recorded."""
    if _captured(run, role, root):
        return CaptureResult.ALREADY_CAPTURED
    if run.prompt is None:
        return CaptureResult.NO_PROMPT
    if not run.build_sha:
        return CaptureResult.NO_BUILD
    trading_mode = await _trading_mode(store, run)
    system, user = split_stored_prompt(run.prompt)
    staged_root = _stage(root, role, run.run_id, run.build_sha, repo)

    event_cycles = EVENT_CYCLES
    if role is AgentRole.DREAMER:
        event_cycles = await store.count_cycles(session_id=run.session_id)
    slice_path = staged_root / "slice.db"
    spec = SliceSpec(run.session_id, run.started_at, run.run_id, event_cycles)
    unrecorded_orders = await build_session_slice(db, slice_path, spec)
    scenario = Scenario(
        role=role,
        run_id=run.run_id,
        session_id=run.session_id,
        strategy=run.strategy,
        cycle_id=run.cycle_id,
        as_of=run.started_at,
        capture=run.build_sha,
        trading_mode=trading_mode,
        event_cycles=event_cycles,
        prod_model=run.model,
        prod_status=run.status,
        prod_result_json=run.result_json,
        user_sha256=sha256(user),
        system_sha256=sha256(system),
        unrecorded_orders=unrecorded_orders,
    )
    await _publish(Bundle(staged_root, scenario), slice_path, run.prompt, root)
    return CaptureResult.CAPTURED


class ProdFetch(NamedTuple):
    """A fetch_webpage query on a PDF, and the summarizer run that answered it."""

    run: ProdRun
    request: FetchRequest


def _answered(run: ProdRun, calls: Sequence[ToolCallRecord]) -> FetchRequest | None:
    """The fetch_webpage call *run* summarized: the first of its caller's calls to
    finish after it started whose query the run's prompt names."""
    for call in calls:
        if call.tool_name != "fetch_webpage" or call.error or call.timestamp < run.started_at:
            continue
        args: dict[str, Any] = json.loads(call.args_json)
        query = args.get("query")
        if query and (run.prompt or "").startswith(summarize_label(query)):
            return FetchRequest(url=args["url"], query=query)
    return None


async def select_fetches(
    store: TrackingStore,
    since: datetime,
    until: datetime,
    *,
    per_session: int | None = None,
    limit: int | None = None,
) -> list[ProdFetch]:
    """fetch_webpage queries on a ``.pdf`` URL that the summarizer answered in
    runs started in ``[since, until)``, the first of each URL, selected like
    :func:`select_runs`."""
    calls: dict[str, list[ToolCallRecord]] = {}
    urls: set[str] = set()
    by_session: dict[str, list[ProdFetch]] = defaultdict(list)
    for run, caller in await _runs_started(store, AgentRole.SUMMARIZE, since, until):
        if caller is None:
            continue
        if caller not in calls:
            calls[caller] = await store.get_tool_calls_by_run(caller)
        request = _answered(run, calls[caller])
        if request is None or request.url in urls:
            continue
        if not urllib.parse.urlsplit(request.url).path.lower().endswith(".pdf"):
            continue
        urls.add(request.url)
        by_session[run.session_id].append(ProdFetch(run, request))
    return sorted(_in_turn(by_session, per_session, limit), key=lambda f: f.run.started_at)


async def _download_pdf(http: AsyncSession, url: str) -> bytes | CaptureResult:
    """The PDF *url* serves now, or why there is none."""
    try:
        validate_fetch_url(url)
        response = await http.get(url)
    except ToolError, ce.RequestException:
        return CaptureResult.NOT_SERVED
    if not 200 <= response.status_code < 300:
        return CaptureResult.NOT_SERVED
    try:
        kind = detect_kind(response.headers.get("content-type", ""), response.content)
    except ToolError:
        return CaptureResult.NOT_A_PDF
    return response.content if kind == "pdf" else CaptureResult.NOT_A_PDF


def _fetch_situation(request: FetchRequest) -> str:
    """What a judge reads about a summarize scenario."""
    return (
        "The trading agent called fetch_webpage on a PDF with a query. A summarizer read "
        "the document's extracted text and wrote the answer the agent received.\n\n"
        f"URL: {request.url}\nQuery: {request.query}"
    )


async def capture_fetch(
    fetch: ProdFetch, *, store: TrackingStore, http: AsyncSession, repo: Path, root: Path
) -> CaptureResult:
    """Bundle *fetch* as a summarize scenario under ``root/summarize/<run id>``,
    with the PDF fetched again through *http*. *repo* holds the build the run
    recorded."""
    run, role = fetch.run, AgentRole.SUMMARIZE
    if _captured(run, role, root):
        return CaptureResult.ALREADY_CAPTURED
    if not run.build_sha:
        return CaptureResult.NO_BUILD
    trading_mode = await _trading_mode(store, run)
    document = await _download_pdf(http, fetch.request.url)
    if isinstance(document, CaptureResult):
        return document

    staged_root = _stage(root, role, run.run_id, run.build_sha, repo)
    (staged_root / DOCUMENT_FILE).write_bytes(document)
    (staged_root / FETCH_FILE).write_text(fetch.request.model_dump_json(indent=1))
    situation = _fetch_situation(fetch.request)
    scenario = Scenario(
        role=role,
        run_id=run.run_id,
        session_id=run.session_id,
        strategy=run.strategy,
        cycle_id=run.cycle_id,
        as_of=run.started_at,
        capture=run.build_sha,
        trading_mode=trading_mode,
        event_cycles=0,
        prod_model=run.model,
        prod_status=run.status,
        prod_result_json=None,
        user_sha256=sha256(situation),
        system_sha256=sha256(""),
    )
    # The trial's store, where it records its run; a summary reads nothing from it.
    slice_path = staged_root / "slice.db"
    async with await TrackingStore.create(db_path=slice_path):
        pass
    await _publish(
        Bundle(staged_root, scenario), slice_path, format_stored_prompt("", situation), root
    )
    return CaptureResult.CAPTURED

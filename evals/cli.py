"""`uv run s eval` — compare agent changes on situations frozen from prod."""

from __future__ import annotations

import asyncio
import logging
import random
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import structlog
import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from evals.data import EXPERIMENTS_DIR, PROD_DB, SCENARIOS_DIR, WORKTREES_DIR

if TYPE_CHECKING:
    from collections.abc import Awaitable, Iterable

    from evals.executors import ModelAccess
    from evals.runner import TrialRecord
    from evals.sandbox.spec import ArmModel
    from evals.scenarios import Bundle, CaptureResult
    from printer.support.types import AgentRole
    from printer.tracking.store import TrackingStore

console = Console()

app = typer.Typer(no_args_is_help=True)


@app.callback()
def _main() -> None:
    """Compare agent changes on situations frozen from prod."""
    # Slices and trial stores each run the migrations; their info lines drown the output.
    structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(logging.WARNING))


def _utc(value: str) -> datetime:
    """An ISO date or time; UTC when it carries no offset."""
    parsed = datetime.fromisoformat(value)
    return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)


def _fail(message: str) -> typer.Exit:
    console.print(f"[red]Error:[/red] {message}")
    return typer.Exit(1)


async def _open_read_only(db: Path) -> TrackingStore:
    """*db* opened read-only; the CLI's error when it's missing or behind this code."""
    from printer.tracking.migrate import SchemaVersionError
    from printer.tracking.store import TrackingStore

    if not db.exists():
        raise _fail(f"{db} not found — copy a prod database there, at this code's schema")
    try:
        return await TrackingStore.open_read_only(db)
    except SchemaVersionError as e:
        remedy = (
            "update this checkout"
            if e.found > e.expected
            else "copy it again, brought to this code's schema"
        )
        raise _fail(f"{db}: {e} — {remedy}") from e


def _role(suite: str) -> AgentRole:
    """The role a ``--suite`` names; only roles a trial can run have suites."""
    from evals.sandbox.roles import ROLES
    from printer.support.types import AgentRole

    if suite not in {role.value for role in ROLES}:
        raise _fail(f"Unknown suite {suite!r}; one of {', '.join(ROLES)}")
    return AgentRole(suite)


def _roles(suite: str | None) -> list[AgentRole]:
    from evals.sandbox.roles import ROLES

    return list(ROLES) if suite is None else [_role(suite)]


@app.command()
def capture(
    suite: Annotated[str, typer.Option(help="Role to capture, e.g. dreamer_screen")],
    since: Annotated[str, typer.Option(help="Runs started at or after this ISO date/time")],
    until: Annotated[str, typer.Option(help="Runs started before this ISO date/time")],
    per_session: Annotated[
        int | None, typer.Option(help="At most this many runs per session, evenly spread")
    ] = None,
    limit: Annotated[int | None, typer.Option(help="At most this many runs overall")] = None,
    db: Annotated[Path, typer.Option(help="Database copy to read")] = PROD_DB,
) -> None:
    """Bundle prod role runs as replay scenarios: slice, strategies, prompt. For
    summarize, a fetch_webpage query on a PDF, the document fetched again now."""
    from printer.support.types import AgentRole

    role = _role(suite)

    async def _capture_all() -> Counter[CaptureResult]:
        async with await _open_read_only(db) as store:
            window = (_utc(since), _utc(until))
            if role is AgentRole.SUMMARIZE:
                return await _capture_fetches(store, *window, per_session, limit)
            return await _capture_runs(store, role, db, *window, per_session, limit)

    for result, count in asyncio.run(_capture_all()).most_common():
        console.print(f"{count} {result}")


async def _capture_runs(
    store: TrackingStore,
    role: AgentRole,
    db: Path,
    since: datetime,
    until: datetime,
    per_session: int | None,
    limit: int | None,
) -> Counter[CaptureResult]:
    from evals.scenarios import capture_run, select_runs
    from printer.support.paths import PROJECT_ROOT

    results: Counter[CaptureResult] = Counter()
    runs = await select_runs(store, role, since, until, per_session=per_session, limit=limit)
    for n, run in enumerate(runs, 1):
        result = await capture_run(
            run, role=role, store=store, db=db, repo=PROJECT_ROOT, root=SCENARIOS_DIR
        )
        results[result] += 1
        console.print(f"[{n}/{len(runs)}] {run.run_id} {run.strategy}: {result}")
    return results


async def _capture_fetches(
    store: TrackingStore,
    since: datetime,
    until: datetime,
    per_session: int | None,
    limit: int | None,
) -> Counter[CaptureResult]:
    from evals.scenarios import capture_fetch, select_fetches
    from printer.support.http import http_session
    from printer.support.paths import PROJECT_ROOT

    results: Counter[CaptureResult] = Counter()
    fetches = await select_fetches(store, since, until, per_session=per_session, limit=limit)
    async with http_session(timeout=60.0) as http:
        for n, fetch in enumerate(fetches, 1):
            result = await capture_fetch(
                fetch, store=store, http=http, repo=PROJECT_ROOT, root=SCENARIOS_DIR
            )
            results[result] += 1
            console.print(f"[{n}/{len(fetches)}] {fetch.run.run_id} {fetch.request.url}: {result}")
    return results


@app.command()
def scenarios(
    suite: Annotated[str | None, typer.Option(help="Only this role's scenarios")] = None,
) -> None:
    """Captured scenarios, with how many orders each slice rewound by heuristic
    rather than from their recorded states (blank: captured before counted)."""
    from evals.scenarios import load_suite

    for role in _roles(suite):
        bundles = load_suite(SCENARIOS_DIR, role)
        if not bundles:
            continue
        table = Table(
            *("scenario", "started (UTC)", "strategy", "capture", "mode", "prod", "rewound"),
            title=f"{role}: {len(bundles)} scenarios",
        )
        for bundle in bundles:
            scenario = bundle.scenario
            table.add_row(
                scenario.run_id,
                f"{scenario.as_of:%Y-%m-%d %H:%M:%S}",
                scenario.strategy,
                scenario.capture[:10],
                scenario.trading_mode,
                scenario.prod_status,
                "" if scenario.unrecorded_orders is None else str(scenario.unrecorded_orders),
            )
        console.print(table)


def _named(value: str, option: str, what: str) -> tuple[str, str]:
    name, sep, rest = value.partition("=")
    if not sep or not rest or not name or not all(c.isalnum() or c in "-_" for c in name):
        raise _fail(f"{option} takes name={what} (name: letters, digits, - or _), not {value!r}")
    return name, rest


def _parse_model(value: str) -> ArmModel:
    from evals.sandbox.spec import ArmModel
    from printer.support.types import AgentHarnessType

    parts = value.split(":")
    if len(parts) != 3 or not all(parts) or parts[0] not in AgentHarnessType:
        raise _fail(f"A model is harness:model:effort, not {value!r}")
    harness, model, effort = parts
    return ArmModel(harness=AgentHarnessType(harness), model=model, effort=effort)


@app.command()
def run(
    suite: Annotated[str, typer.Option(help="Role whose captured scenarios to run")],
    arm: Annotated[
        list[str], typer.Option(help="name=SOURCE: 'worktree' or a commit-ish; repeatable")
    ],
    own_mandate: Annotated[
        list[str] | None,
        typer.Option(help="Arm that loads its own strategies/ instead of the scenario's"),
    ] = None,
    model: Annotated[
        str,
        typer.Option(
            help="harness:model:effort the arms run the role on; Claude uses .env.prod's "
            "API key or sign-in, custom_openai the login CUSTOM_OPENAI__AUTH_MODE selects"
        ),
    ] = "noop:noop:medium",
    arm_model: Annotated[
        list[str] | None,
        typer.Option(help="name=HARNESS:MODEL:EFFORT: this arm's model instead; repeatable"),
    ] = None,
    scenario: Annotated[
        list[str] | None, typer.Option(help="Only these scenario ids; repeatable")
    ] = None,
    concurrency: Annotated[int, typer.Option(help="Trials at a time")] = 4,
    seed: Annotated[int | None, typer.Option(help="Arm-order seed (random by default)")] = None,
) -> None:
    """Run every captured scenario of a role on each arm."""
    from evals.checkouts import CheckoutError, checkout, resolve_source, sync_environment
    from evals.executors import (
        Executor,
        ModelAccessError,
        SubprocessExecutor,
        model_access,
    )
    from evals.runner import Arm, Experiment, run_experiment
    from evals.scenarios import load_suite
    from printer.support.paths import PROJECT_ROOT
    from printer.support.types import AgentHarnessType

    role = _role(suite)
    bundles = load_suite(SCENARIOS_DIR, role)
    if scenario:
        if missing := set(scenario) - {b.scenario.run_id for b in bundles}:
            raise _fail(f"No {role} scenario {', '.join(sorted(missing))}")
        bundles = [b for b in bundles if b.scenario.run_id in scenario]
    if not bundles:
        raise _fail(f"No {role} scenarios captured; run: uv run s eval capture")
    sources = [_named(value, "--arm", "SOURCE") for value in arm]
    names = [name for name, _ in sources]
    if len(set(names)) != len(names):
        raise _fail("Arm names must be unique")
    own = set(own_mandate or ())
    arm_models = [_named(v, "--arm-model", "HARNESS:MODEL:EFFORT") for v in arm_model or ()]
    models = {name: _parse_model(m) for name, m in arm_models}
    if len(models) != len(arm_models):
        raise _fail("One --arm-model per arm")
    if unknown := (own | set(models)) - set(names):
        raise _fail(f"--own-mandate or --arm-model names no arm: {', '.join(sorted(unknown))}")

    default = _parse_model(model)
    access: dict[AgentHarnessType, ModelAccess] = {}
    # What each arm's trials reach their model through, by arm.
    via: dict[str, str] = {}
    arms: list[Arm] = []
    executors: dict[str, Executor] = {}
    try:
        for name, source in sources:
            arm_spec = models.get(name, default)
            if arm_spec.harness not in access:
                access[arm_spec.harness] = model_access(arm_spec.harness, PROJECT_ROOT)
            arm_access = access[arm_spec.harness]
            via[name] = arm_access.label
            sha = resolve_source(PROJECT_ROOT, source)
            checked_out = checkout(PROJECT_ROOT, sha, WORKTREES_DIR)
            sync_environment(checked_out)
            own_strategies = checked_out.path / "strategies" if name in own else None
            arms.append(
                Arm(
                    name=name,
                    source=source,
                    sha=sha,
                    model=arm_spec,
                    own_strategies=own_strategies,
                )
            )
            executors[name] = SubprocessExecutor(checked_out, arm_access)
            console.print(
                f"arm {name}: {source} → {sha[:10]} on {arm_spec.harness}:{arm_spec.model}"
                f":{arm_spec.effort} via {arm_access.label} at {checked_out.path}"
            )
    except (CheckoutError, ModelAccessError) as e:
        raise _fail(str(e)) from e

    now = datetime.now(UTC)
    experiment = Experiment(
        id=f"{now:%Y%m%dT%H%M%SZ}-{role}",
        role=role,
        scenario_ids=[b.scenario.run_id for b in bundles],
        arms=arms,
        concurrency=concurrency,
        seed=random.randrange(2**32) if seed is None else seed,
        created_at=now,
    )
    total = len(bundles) * len(arms)
    done = 0

    def progress(record: TrialRecord) -> None:
        nonlocal done
        done += 1
        state = _trial_state(record, via[record.arm])
        console.print(f"[{done}/{total}] {record.scenario_id} {record.arm}: {state}")

    stopped_by = asyncio.run(
        _closing(
            run_experiment(
                experiment,
                EXPERIMENTS_DIR / experiment.id,
                {b.scenario.run_id: b for b in bundles},
                executors,
                progress,
            ),
            access.values(),
        )
    )
    console.print(f"Experiment {experiment.id}")
    _show(experiment.id, diffs=False)
    if stopped_by is not None:
        state = _trial_state(stopped_by, via[stopped_by.arm])
        raise _fail(
            f"Stopped after {done} of {total} trials: {stopped_by.scenario_id} "
            f"{stopped_by.arm} ended with its sign-in not serving ({state}): "
            f"{escape(_why(stopped_by))}"
        )


async def _closing[T](work: Awaitable[T], accesses: Iterable[ModelAccess]) -> T:
    """*work*'s result, once *accesses* have settled what they had in flight."""
    try:
        return await work
    finally:
        for access in accesses:
            await access.aclose()


def _trial_state(record: TrialRecord, via: str) -> str:
    """How *record*'s trial ended, its sign-in named as *via* when it wasn't serving."""
    from evals.executors import ExecutorFailure

    outcome, run = record.outcome, record.run
    if isinstance(outcome, ExecutorFailure):
        if outcome.no_access:
            return "[red]no model access[/red]"
        return f"[red]executor failed (exit {outcome.returncode})[/red]"
    if run is None:
        return f"skipped: {outcome.skipped}"
    state = (
        f"run {run.status}; user {'=' if run.user_matches_prod else '≠'} prod, "
        f"system {'=' if run.system_matches_prod else '≠'} prod"
    )
    if outcome.error_type:
        state += f"; ended on {outcome.error_type}"
    if outcome.sign_in_down:
        state += f"; [yellow]not serving: {via} {outcome.sign_in_down}[/yellow]"
    return state


def _why(record: TrialRecord) -> str:
    """Why a trial ended without its result, as its run or its executor said."""
    from evals.executors import ExecutorFailure

    if isinstance(record.outcome, ExecutorFailure):
        return record.outcome.detail
    return (record.run.error if record.run else None) or "no reason recorded"


def _latest_experiment() -> str:
    found = sorted(p.name for p in EXPERIMENTS_DIR.iterdir()) if EXPERIMENTS_DIR.exists() else []
    if not found:
        raise _fail("No experiments yet")
    return found[-1]


def _clip(line: str | None) -> str:
    if line is None:
        return "(ended)"
    return line if len(line) <= 160 else line[:157] + "..."


def _show(experiment_id: str, *, diffs: bool) -> None:
    from evals.executors import ExecutorFailure
    from evals.runner import (
        PROMPT_FILE,
        against_prod,
        first_difference,
        load_experiment,
        paired_decisions,
        trial_dir,
    )
    from evals.sandbox.spec import Skip, TrialOutput
    from evals.scenarios import load_suite
    from printer.support.utils import split_stored_prompt

    exp_dir = EXPERIMENTS_DIR / experiment_id
    if not exp_dir.is_dir():
        raise _fail(f"No experiment {experiment_id}")
    experiment, records = load_experiment(exp_dir)
    bundles: dict[str, Bundle] = {
        b.scenario.run_id: b for b in load_suite(SCENARIOS_DIR, experiment.role)
    }
    groups: dict[tuple[str, str], list[TrialRecord]] = {}
    for record in records:
        capture = bundles[record.scenario_id].scenario.capture[:10]
        groups.setdefault((record.arm, capture), []).append(record)

    table = Table(
        *("arm", "capture", "trials", "ran", "not due", "forced", "exec failed"),
        *("user = prod", "system = prod", "both", "searched", "run status"),
        title=f"{experiment.id}: {len(records)} trials",
        caption="; ".join(
            f"{a.name}: {a.sha[:10]} on {a.model.harness}:{a.model.model}:{a.model.effort}"
            for a in experiment.arms
        ),
    )
    arm_order = {a.name: i for i, a in enumerate(experiment.arms)}
    for (arm, capture), group in sorted(
        groups.items(), key=lambda g: (arm_order[g[0][0]], g[0][1])
    ):
        runs = [r.run for r in group if r.run is not None]
        skipped = Counter(
            r.outcome.skipped
            for r in group
            if isinstance(r.outcome, TrialOutput) and r.outcome.skipped is not None
        )
        table.add_row(
            arm,
            capture,
            str(len(group)),
            str(len(runs)),
            str(skipped[Skip.NOT_DUE]),
            str(skipped[Skip.FORCED_REVIEW]),
            str(sum(1 for r in group if isinstance(r.outcome, ExecutorFailure))),
            str(sum(1 for r in runs if r.user_matches_prod)),
            str(sum(1 for r in runs if r.system_matches_prod)),
            str(sum(1 for r in runs if r.user_matches_prod and r.system_matches_prod)),
            str(sum(1 for r in runs if r.web_searches)),
            ", ".join(f"{s} x{n}" for s, n in Counter(r.status for r in runs).most_common()),
        )
    console.print(table)
    scenarios = {run_id: b.scenario for run_id, b in bundles.items()}
    paired = paired_decisions([a.name for a in experiment.arms], records)
    paired += [d for d in against_prod(experiment.arms, records, scenarios) if d.pairs]
    if paired:
        decisions = Table(
            *("decision", "arms", "pairs", "yes", "only yes", "p (exact)"),
            title="Paired decisions",
            caption="vs prod: trials that reproduced prod's prompt on the model prod ran",
        )
        for d in paired:
            decisions.add_row(
                d.decision,
                " vs ".join(d.arms),
                str(d.pairs),
                " / ".join(map(str, d.yes)),
                " / ".join(map(str, d.only)),
                f"{d.p_value:.3g}",
            )
        console.print(decisions)
    _print_judgments(exp_dir)
    if not diffs:
        return
    for record in records:
        run = record.run
        if run is None or (run.user_matches_prod and run.system_matches_prod):
            continue
        prod = split_stored_prompt(bundles[record.scenario_id].prompt.read_bytes().decode())
        trial_prompt = trial_dir(exp_dir, record.scenario_id, record.arm) / PROMPT_FILE
        trial = split_stored_prompt(trial_prompt.read_bytes().decode())
        for half, ours, theirs in (("system", prod[0], trial[0]), ("user", prod[1], trial[1])):
            if (found := first_difference(ours, theirs)) is not None:
                number, prod_line, trial_line = found
                console.print(
                    f"{record.scenario_id} {record.arm} {half} line {number}:\n"
                    f"  prod:  {_clip(prod_line)}\n  trial: {_clip(trial_line)}",
                    markup=False,
                    highlight=False,
                )


def _print_judgments(exp_dir: Path) -> None:
    from evals.judge import label_counts, load_judgments, summarize

    judged = [js for js in load_judgments(exp_dir) if js]
    if not judged:
        return
    labels = Table(
        *("arms", "arm", "label", "values"),
        title="Findings as the judge labelled them (each one in both orders)",
    )
    table = Table(
        *("arms", "judged", "wins", "ties", "splits", "failed", "p (exact)"),
        title="Judged outputs (both orders must agree for a win)",
    )
    for judgments in judged:
        s = summarize(judgments[0].first, judgments[0].second, judgments)
        pair = f"{s.first} vs {s.second}"
        for arm, by_label in label_counts(judgments).items():
            for label, values in by_label.items():
                total = values.total()
                shares = ", ".join(f"{v} {n} ({n / total:.0%})" for v, n in values.most_common())
                labels.add_row(pair, arm, label, shares)
        table.add_row(
            pair,
            str(len(judgments)),
            " / ".join(map(str, s.wins)),
            str(s.ties),
            str(s.splits),
            str(s.failed),
            f"{s.p_value:.3g}",
        )
    if labels.row_count:
        console.print(labels)
    console.print(table)


@app.command()
def judge(
    arms: Annotated[str, typer.Option(help="FIRST,SECOND: the two arms to compare")],
    experiment: Annotated[
        str | None, typer.Argument(help="Experiment id (the latest by default)")
    ] = None,
    model: Annotated[
        str, typer.Option(help="harness:model:effort of the judge")
    ] = "claude_agent_sdk:claude-sonnet-5-6:medium",
    concurrency: Annotated[int, typer.Option(help="Scenarios judged at a time")] = 4,
    timeout: Annotated[float, typer.Option(help="Seconds each judge call may take")] = 300.0,
) -> None:
    """Judge two arms' outputs on the same scenarios by the role's rubric, blind to
    which arm wrote which and asked in both orders. Judges the scenarios both arms
    have finished and that aren't judged yet, so it can run again after more
    trials, or after a judge run that stopped."""
    import shutil

    from evals.executors import IsolatedCompleter, ModelAccessError, model_access
    from evals.judge import JudgeError, Judgment, judge_arms, judgments_file, read_judgments
    from evals.runner import load_experiment
    from evals.scenarios import load_suite
    from printer.support.paths import PROJECT_ROOT
    from printer.support.utils import pluralize

    experiment_id = experiment or _latest_experiment()
    exp_dir = EXPERIMENTS_DIR / experiment_id
    if not exp_dir.is_dir():
        raise _fail(f"No experiment {experiment_id}")
    loaded, records = load_experiment(exp_dir)
    first, _, second = arms.partition(",")
    if {first, second} - {a.name for a in loaded.arms} or first == second:
        raise _fail(f"--arms names two of this experiment's arms, not {arms!r}")
    out = judgments_file(exp_dir, first, second)
    judged = {j.scenario_id for j in read_judgments(out)}
    judge_model = _parse_model(model)
    try:
        access = model_access(judge_model.harness, PROJECT_ROOT)
    except ModelAccessError as e:
        raise _fail(str(e)) from e
    workdir = exp_dir / "judge" / f"{first}.{second}"
    # What a stopped run left of a scenario it didn't finish.
    for leftover in workdir.iterdir() if workdir.is_dir() else ():
        if leftover.name not in judged:
            shutil.rmtree(leftover)
    bundles = {b.scenario.run_id: b for b in load_suite(SCENARIOS_DIR, loaded.role)}
    completer = IsolatedCompleter(judge_model, access, timeout)

    def keep(judgment: Judgment) -> None:
        with out.open("a") as written:
            written.write(judgment.model_dump_json() + "\n")
        console.print(f"{judgment.scenario_id}: {judgment.outcome}")

    try:
        judgments = asyncio.run(
            _closing(
                judge_arms(
                    loaded.role,
                    records,
                    bundles,
                    first,
                    second,
                    completer,
                    workdir,
                    concurrency,
                    keep,
                    judged,
                ),
                (access,),
            )
        )
    except (JudgeError, ModelAccessError) as e:
        raise _fail(f"{e}; what was judged is in {out}, and running again continues") from e
    finally:
        if completer.unanswered:
            calls = pluralize(completer.unanswered, "judge call")
            console.print(f"[yellow]{access.label} left {calls} unanswered[/yellow]")
    console.print(f"{len(judgments)} scenarios judged, {len(judged)} before → {out}")
    _print_judgments(exp_dir)


@app.command()
def show(
    experiment: Annotated[
        str | None, typer.Argument(help="Experiment id (the latest by default)")
    ] = None,
    diffs: Annotated[
        bool, typer.Option(help="Print the first differing line of each prompt half off prod")
    ] = False,
) -> None:
    """An experiment's trials by arm and capture code (did each re-gather prod's
    prompt?), and each pair of arms' yes/no decisions on the same trials."""
    _show(experiment or _latest_experiment(), diffs=diffs)

"""Experiments: a suite's scenarios run on each arm, as many trials at once as
the experiment allows.

Trials start blocked by scenario, with the arms of each block in a seeded
shuffle, so no arm systematically runs first or later. Each finished trial
appends its record to ``results.jsonl``.
"""

import asyncio
import contextlib
import itertools
import json
import math
import random
import sqlite3
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from evals.executors import Executor, ExecutorFailure
from evals.sandbox.spec import ArmModel, TrialOutput
from evals.scenarios import Bundle, Scenario, sha256
from printer.harnesses.base import CREDENTIAL_ERROR_TYPES
from printer.harnesses.models import CLAUDE_WEB_SEARCH_TOOL, OPENAI_WEB_SEARCH_TOOL
from printer.support.types import AgentRole
from printer.support.utils import gather_bounded, split_stored_prompt

EXPERIMENT_FILE = "experiment.json"
RESULTS_FILE = "results.jsonl"
# A trial's re-gathered prompt as its run stored it; the trial store itself is deleted.
PROMPT_FILE = "prompt.txt"
_STORE_FILE = "store.db"


class Arm(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    # As given: ``worktree`` or a commit-ish.
    source: str
    sha: str
    model: ArmModel
    # The arm's own strategies tree, to test a mandate; trials load the
    # scenario's frozen one otherwise.
    own_strategies: Path | None = None


class Experiment(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    role: AgentRole
    scenario_ids: list[str]
    arms: list[Arm]
    concurrency: int
    seed: int
    created_at: datetime


class TrialRun(BaseModel):
    """The role run a trial recorded, against prod's."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: str
    user_sha256: str
    system_sha256: str
    user_matches_prod: bool
    system_matches_prod: bool
    result: dict[str, Any] | None
    # Searches of the provider's own web search: prod's roles almost never search,
    # and a search reads the web as it is now, after the scenario.
    web_searches: int = 0
    # What the run recorded using, as its harness reported it.
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: str | None = None
    # Tool calls the run's limits refused: its read budget, or its time running out.
    refused_calls: int = 0
    # Why the run failed, as it recorded it.
    error: str | None = None


class TrialRecord(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    experiment_id: str
    scenario_id: str
    arm: str
    arm_sha: str
    duration_seconds: float
    outcome: TrialOutput | ExecutorFailure
    # Set when the trial ran the role.
    run: TrialRun | None = None


def trial_order(experiment: Experiment) -> list[tuple[str, Arm]]:
    """``(scenario id, arm)`` in run order."""
    rng = random.Random(experiment.seed)
    order: list[tuple[str, Arm]] = []
    for scenario_id in experiment.scenario_ids:
        block = list(experiment.arms)
        rng.shuffle(block)
        order += [(scenario_id, arm) for arm in block]
    return order


def trial_dir(exp_dir: Path, scenario_id: str, arm: str) -> Path:
    return exp_dir / "trials" / scenario_id / arm


def load_experiment(exp_dir: Path) -> tuple[Experiment, list[TrialRecord]]:
    experiment = Experiment.model_validate_json((exp_dir / EXPERIMENT_FILE).read_text())
    results = exp_dir / RESULTS_FILE
    lines = results.read_text().splitlines() if results.exists() else []
    # Stored records may come from an older version.
    return experiment, [TrialRecord.model_validate_json(line, extra="ignore") for line in lines]


def _read_run(scenario: Scenario, run_id: str, store: Path, directory: Path) -> TrialRun:
    # Plain sqlite: the store is at the arm's schema, which a read-only
    # TrackingStore (this code's schema) would refuse.
    with contextlib.closing(sqlite3.connect(store)) as conn:
        row = conn.execute(
            "SELECT status, prompt, result_json, input_tokens, output_tokens, cost_usd, error "
            "FROM agent_runs WHERE id = ?",
            (run_id,),
        ).fetchone()
        (web_searches,) = conn.execute(
            "SELECT COUNT(*) FROM cycle_events WHERE run_id = ? AND event_type = 'tool_call' "
            "AND tool_name IN (?, ?)",
            (run_id, CLAUDE_WEB_SEARCH_TOOL, OPENAI_WEB_SEARCH_TOOL),
        ).fetchone()
        # Every call since the run started is its own or its subagents': the slice ends earlier.
        (refused_calls,) = conn.execute(
            "SELECT COUNT(*) FROM tool_calls WHERE refused = 1 AND timestamp >= "
            "(SELECT started_at FROM agent_runs WHERE id = ?)",
            (run_id,),
        ).fetchone()
    if row is None or row[1] is None:
        msg = f"Trial run {run_id} left no stored prompt in {store}"
        raise ValueError(msg)
    status, prompt, result_json, input_tokens, output_tokens, cost_usd, error = row
    (directory / PROMPT_FILE).write_bytes(prompt.encode())
    system, user = split_stored_prompt(prompt)
    user_hash, system_hash = sha256(user), sha256(system)
    return TrialRun(
        status=status,
        user_sha256=user_hash,
        system_sha256=system_hash,
        user_matches_prod=user_hash == scenario.user_sha256,
        system_matches_prod=system_hash == scenario.system_sha256,
        result=json.loads(result_json) if result_json else None,
        web_searches=web_searches,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cost_usd=cost_usd,
        refused_calls=refused_calls,
        error=error,
    )


async def _run_trial(
    experiment: Experiment,
    exp_dir: Path,
    bundle: Bundle,
    arm: Arm,
    executor: Executor,
) -> TrialRecord:
    scenario = bundle.scenario
    directory = trial_dir(exp_dir, scenario.run_id, arm.name)
    directory.mkdir(parents=True)
    store = directory / _STORE_FILE
    spec = scenario.trial_spec(
        store=store,
        strategies=arm.own_strategies or bundle.strategies,
        model=arm.model,
        inputs=bundle.root,
    )
    try:
        await asyncio.to_thread(bundle.unpack_slice, store)
        started = time.monotonic()
        outcome = await executor.run(spec, directory)
        duration = time.monotonic() - started
        run = None
        if isinstance(outcome, TrialOutput) and outcome.run_id is not None:
            run = await asyncio.to_thread(_read_run, scenario, outcome.run_id, store, directory)
    finally:
        for path in directory.glob(f"{_STORE_FILE}*"):
            path.unlink()
    return TrialRecord(
        experiment_id=experiment.id,
        scenario_id=scenario.run_id,
        arm=arm.name,
        arm_sha=arm.sha,
        duration_seconds=duration,
        outcome=outcome,
        run=run,
    )


def _sign_in_not_serving(record: TrialRecord) -> bool:
    """The trial's run ended because its sign-in couldn't serve it (capped or refused),
    or its access had nothing to give it."""
    outcome = record.outcome
    if isinstance(outcome, ExecutorFailure):
        return outcome.no_access
    return outcome.error_type in CREDENTIAL_ERROR_TYPES


async def run_experiment(
    experiment: Experiment,
    exp_dir: Path,
    bundles: Mapping[str, Bundle],
    executors: Mapping[str, Executor],
    on_record: Callable[[TrialRecord], None],
) -> TrialRecord | None:
    """Run the trials of *experiment* into *exp_dir*, which must not exist;
    *bundles* are keyed by scenario id, *executors* by arm name.

    Once a trial ends with no sign-in serving it, the ones not yet started are
    left unrun, since they would meet the same sign-in (a plan at its usage limit,
    a lost sign-in): that trial's record is returned, None when every trial ran."""
    exp_dir.mkdir(parents=True)
    (exp_dir / EXPERIMENT_FILE).write_text(experiment.model_dump_json(indent=1))
    results = exp_dir / RESULTS_FILE
    stopped_by: TrialRecord | None = None

    async def trial(scenario_id: str, arm: Arm) -> None:
        nonlocal stopped_by
        if stopped_by is not None:
            return
        record = await _run_trial(
            experiment, exp_dir, bundles[scenario_id], arm, executors[arm.name]
        )
        with results.open("a") as out:
            out.write(record.model_dump_json() + "\n")
        on_record(record)
        if stopped_by is None and _sign_in_not_serving(record):
            stopped_by = record

    await gather_bounded(
        (trial(*planned) for planned in trial_order(experiment)), limit=experiment.concurrency
    )
    return stopped_by


def first_difference(prod: str, trial: str) -> tuple[int, str | None, str | None] | None:
    """``(line number, prod line, trial line)`` of the first line that differs;
    a side that ended early reads None."""
    for number, (ours, theirs) in enumerate(
        itertools.zip_longest(prod.split("\n"), trial.split("\n")), 1
    ):
        if ours != theirs:
            return number, ours, theirs
    return None


@dataclass(frozen=True, slots=True)
class PairedDecision:
    """One yes/no decision of two arms on the same trials: how often each said
    yes, where they disagreed, and the exact McNemar p-value of the disagreement."""

    decision: str
    arms: tuple[str, str]
    pairs: int
    yes: tuple[int, int]
    only: tuple[int, int]
    p_value: float


def exact_sign_test(only_a: int, only_b: int) -> float:
    """Two-sided exact p that outcomes split *only_a* to *only_b* by chance, when
    each is equally likely: McNemar's test on disagreements, or a sign test on wins."""
    n = only_a + only_b
    tail = sum(math.comb(n, i) for i in range(min(only_a, only_b) + 1))
    return min(1.0, 2 * tail / (1 << n))


Decisions = Mapping[str, Mapping[str, bool]]


def _yes_no(result: Mapping[str, Any]) -> dict[str, bool]:
    return {k: v for k, v in result.items() if isinstance(v, bool)}


def _pair(a: str, ours: Decisions, b: str, theirs: Decisions) -> list[PairedDecision]:
    """*a* against *b* on every yes/no field, over the scenarios both decided."""
    fields = sorted({f for d in (*ours.values(), *theirs.values()) for f in d})
    paired: list[PairedDecision] = []
    for field_name in fields:
        both = [
            (mine[field_name], other[field_name])
            for scenario_id, mine in ours.items()
            if field_name in mine and field_name in (other := theirs.get(scenario_id, {}))
        ]
        only_a = sum(1 for x, y in both if x and not y)
        only_b = sum(1 for x, y in both if y and not x)
        paired.append(
            PairedDecision(
                decision=field_name,
                arms=(a, b),
                pairs=len(both),
                yes=(sum(x for x, _ in both), sum(y for _, y in both)),
                only=(only_a, only_b),
                p_value=exact_sign_test(only_a, only_b),
            )
        )
    return paired


def paired_decisions(arms: Sequence[str], records: Sequence[TrialRecord]) -> list[PairedDecision]:
    """Every pair of *arms* on every top-level yes/no field of the role's output,
    over the scenarios where both arms produced it."""
    decisions: dict[str, dict[str, dict[str, bool]]] = {arm: {} for arm in arms}
    for record in records:
        if record.run is not None and record.run.result is not None:
            decisions[record.arm][record.scenario_id] = _yes_no(record.run.result)
    return [
        row
        for a, b in itertools.combinations(arms, 2)
        for row in _pair(a, decisions[a], b, decisions[b])
    ]


PROD = "prod"


def against_prod(
    arms: Sequence[Arm], records: Sequence[TrialRecord], scenarios: Mapping[str, Scenario]
) -> list[PairedDecision]:
    """Each arm against prod's own decisions, on the trials that reproduced prod's
    prompt on the model prod ran: how far replay alone is from prod."""
    prod = {
        s.run_id: _yes_no(json.loads(s.prod_result_json))
        for s in scenarios.values()
        if s.prod_result_json
    }
    rows: list[PairedDecision] = []
    for arm in arms:
        faithful = {
            r.scenario_id: _yes_no(r.run.result)
            for r in records
            if r.arm == arm.name
            and r.run is not None
            and r.run.result is not None
            and r.run.user_matches_prod
            and r.run.system_matches_prod
            and (prod_model := scenarios[r.scenario_id].prod_model) is not None
            and prod_model.ran_on(arm.model)
        }
        rows += _pair(arm.name, faithful, PROD, prod)
    return rows

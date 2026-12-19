"""Blind pairwise judging: which of two arms' outputs on the same scenario better
meets the role's rubric, asked in both orders so the judge's lean toward either
position cancels out.

A rubric is the operator's statement of what the role's output is for, kept in
``evals/rubrics/<role>.md``: fixed across the changes it judges, so a candidate's
own instructions never grade it. It may also ask the judge for a ledger, a line
of labels per finding, which is read back from the replies.
"""

import json
import re
from collections import Counter
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from evals.runner import TrialRecord, exact_sign_test
from evals.scenarios import Bundle
from printer.support.types import AgentRole
from printer.support.utils import gather_bounded, split_stored_prompt

RUBRICS_DIR = Path(__file__).parent / "rubrics"

# A judge call: the prompt and a directory of its own, to the reply (None when it failed).
Complete = Callable[[str, Path], Awaitable[str | None]]


class JudgeError(ValueError):
    """An experiment can't be judged; the message says why."""


class Verdict(StrEnum):
    X = "X"
    Y = "Y"
    TIE = "TIE"


class Judgment(BaseModel):
    """One scenario judged twice: with the first arm shown as X, then as Y.
    A verdict is None when the judge's reply gave none."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    scenario_id: str
    first: str
    second: str
    first_as_x: Verdict | None
    first_as_y: Verdict | None
    replies: tuple[str, str]

    @property
    def winner(self) -> str | None:
        """The arm both orders preferred; None on a tie, a split or a failure."""
        if (self.first_as_x, self.first_as_y) == (Verdict.X, Verdict.Y):
            return self.first
        if (self.first_as_x, self.first_as_y) == (Verdict.Y, Verdict.X):
            return self.second
        return None

    @property
    def outcome(self) -> str:
        """The winning arm, or ``tie``, ``split`` (the orders disagreed) or ``failed``."""
        if self.first_as_x is None or self.first_as_y is None:
            return "failed"
        return self.winner or ("tie" if self.consistent else "split")

    @property
    def consistent(self) -> bool:
        """Both orders said the same about the arms: the same winner, or both a tie."""
        return self.winner is not None or self.first_as_x is self.first_as_y is Verdict.TIE


def rubric(role: AgentRole) -> str:
    path = RUBRICS_DIR / f"{role}.md"
    if not path.exists():
        msg = f"No rubric for {role}; write {path}"
        raise JudgeError(msg)
    return path.read_text()


def render_output(result: Mapping[str, Any]) -> str:
    """A role's structured output for reading: text fields as written, the rest as JSON."""
    return "\n\n".join(
        f"### {name}\n\n"
        f"{value if isinstance(value, str) else json.dumps(value, indent=1, ensure_ascii=False)}"
        for name, value in result.items()
    )


def judge_prompt(rubric_text: str, situation: str, x: str, y: str) -> str:
    return (
        f"{rubric_text.strip()}\n\n"
        f"<material>\n{situation}\n</material>\n\n"
        f"<output_x>\n{x}\n</output_x>\n\n<output_y>\n{y}\n</output_y>\n\n"
        "Compare output X and output Y against the criteria above. Explain briefly, then "
        "end with one line: VERDICT: X, VERDICT: Y or VERDICT: TIE."
    )


# A verdict line as models write it: bold, quoted, as a heading, or followed by a remark.
_VERDICT_LINE = re.compile(r"^[\s#>*_`-]*VERDICT[\s*_`]*:[\s*_`]*(X|Y|TIE)\b", re.IGNORECASE)


def parse_verdict(reply: str | None) -> Verdict | None:
    """The verdict on the reply's last verdict line, if it gave one."""
    for line in reversed((reply or "").splitlines()):
        if match := _VERDICT_LINE.match(line):
            return Verdict(match.group(1).upper())
    return None


async def judge_arms(
    role: AgentRole,
    records: Sequence[TrialRecord],
    bundles: Mapping[str, Bundle],
    first: str,
    second: str,
    complete: Complete,
    workdir: Path,
    concurrency: int,
    on_judged: Callable[[Judgment], None] = lambda _: None,
    judged: Collection[str] = (),
) -> list[Judgment]:
    """Judge *first* against *second* on every scenario where both produced an
    output, bar those already *judged*. A call that gets no reply ends the run:
    the next would meet the same model access."""
    rubric_text = rubric(role)
    outputs = {
        (r.scenario_id, r.arm): r.run.result
        for r in records
        if r.run is not None and r.run.result is not None
    }
    scenario_ids = sorted(
        s for s, arm in outputs if arm == first and (s, second) in outputs and s not in judged
    )

    async def judge(scenario_id: str) -> Judgment:
        situation = split_stored_prompt(bundles[scenario_id].prompt.read_bytes().decode())[1]
        ours = render_output(outputs[scenario_id, first])
        theirs = render_output(outputs[scenario_id, second])
        root = workdir / scenario_id
        replies: list[str] = []
        for position, x, y in (("x", ours, theirs), ("y", theirs, ours)):
            reply = await complete(judge_prompt(rubric_text, situation, x, y), root / position)
            if reply is None:
                msg = f"The judge got no reply on {scenario_id}"
                raise JudgeError(msg)
            replies.append(reply)
        as_x, as_y = replies
        judgment = Judgment(
            scenario_id=scenario_id,
            first=first,
            second=second,
            first_as_x=parse_verdict(as_x),
            first_as_y=parse_verdict(as_y),
            replies=(as_x, as_y),
        )
        on_judged(judgment)
        return judgment

    return list(await gather_bounded((judge(s) for s in scenario_ids), limit=concurrency))


# A ledger line: ``X1 | key: value | ... | text``, as models write it.
_LEDGER_LINE = re.compile(r"^[\s#>*_`-]*([XY])\s*(\d+)[\s*_`]*\|(.+)$", re.IGNORECASE)
_LABEL = re.compile(r"^[\s*_`]*([a-z][a-z ]*?)[\s*_`]*:[\s*_`]*(.*?)[\s*_`]*$", re.IGNORECASE)
_REFERENCE = re.compile(r"\b[XY]\s*\d+\b", re.IGNORECASE)


def parse_ledger(reply: str) -> dict[str, dict[int, dict[str, str]]]:
    """The labels a reply's ledger gave each finding, by output (``X`` or ``Y``)
    and finding number, lower-cased. A finding listed twice keeps its last line;
    the text that ends a line is left out."""
    ledger: dict[str, dict[int, dict[str, str]]] = {"X": {}, "Y": {}}
    for line in reply.splitlines():
        if not (found := _LEDGER_LINE.match(line)):
            continue
        *labelled, _ = found.group(3).split("|")
        labels = {
            label.group(1).lower(): label.group(2).lower()
            for part in labelled
            if (label := _LABEL.match(part))
        }
        if labels:
            ledger[found.group(1).upper()][int(found.group(2))] = labels
    return ledger


def label_counts(judgments: Sequence[Judgment]) -> dict[str, dict[str, Counter[str]]]:
    """By arm and label, how often each value was given over both orders'
    ledgers; a value that names findings of the other output counts as
    ``a finding``."""
    counts: dict[str, dict[str, Counter[str]]] = {}
    for judgment in judgments:
        orders = ((judgment.first, judgment.second), (judgment.second, judgment.first))
        for reply, arms in zip(judgment.replies, orders, strict=True):
            ledger = parse_ledger(reply)
            for side, arm in zip("XY", arms, strict=True):
                for labels in ledger[side].values():
                    for label, value in labels.items():
                        value = "a finding" if _REFERENCE.search(value) else value
                        counts.setdefault(arm, {}).setdefault(label, Counter())[value] += 1
    return counts


def judgments_file(exp_dir: Path, first: str, second: str) -> Path:
    return exp_dir / f"judgments.{first}.{second}.jsonl"


def read_judgments(path: Path) -> list[Judgment]:
    """The judgments written to *path* so far; none when it doesn't exist."""
    lines = path.read_text().splitlines() if path.exists() else []
    return [Judgment.model_validate_json(line) for line in lines]


def load_judgments(exp_dir: Path) -> list[list[Judgment]]:
    """Every pair of arms judged in *exp_dir*, each as its scenarios' judgments."""
    return [read_judgments(path) for path in sorted(exp_dir.glob("judgments.*.jsonl"))]


@dataclass(frozen=True, slots=True)
class JudgeSummary:
    """How a pair of arms fared: wins where both orders agreed, ties both orders
    called, splits where the orders disagreed, and failed calls."""

    first: str
    second: str
    wins: tuple[int, int]
    ties: int
    splits: int
    failed: int
    p_value: float


def summarize(first: str, second: str, judgments: Sequence[Judgment]) -> JudgeSummary:
    outcomes = Counter(j.outcome for j in judgments)
    wins = (outcomes[first], outcomes[second])
    return JudgeSummary(
        first=first,
        second=second,
        wins=wins,
        ties=outcomes["tie"],
        splits=outcomes["split"],
        failed=outcomes["failed"],
        p_value=exact_sign_test(*wins),
    )

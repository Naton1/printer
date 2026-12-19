"""Judging two arms' outputs blind, in both orders, by the role's rubric."""

from pathlib import Path
from typing import Any

import pytest

from evals import judge
from evals.judge import (
    JudgeError,
    Judgment,
    Verdict,
    judge_arms,
    label_counts,
    parse_ledger,
    parse_verdict,
    render_output,
    summarize,
)
from evals.runner import TrialRecord, TrialRun
from evals.sandbox.spec import TrialOutput
from evals.scenarios import Bundle
from printer.support.types import AgentRole
from printer.support.utils import format_stored_prompt
from tests.cycle_fixtures import NOW
from tests.helpers import make_scenario

ROLE = AgentRole.LIGHT_DREAMER


@pytest.mark.parametrize(
    ("reply", "verdict"),
    [
        ("X is tighter.\nVERDICT: X", Verdict.X),
        ("**VERDICT: y**", Verdict.Y),
        ("`VERDICT: TIE`", Verdict.TIE),
        ("**Verdict**: X", Verdict.X),
        ("### VERDICT: Y", Verdict.Y),
        ("> VERDICT: X (clearly)", Verdict.X),
        ("VERDICT: X\nOn reflection:\nVERDICT: Y.", Verdict.Y),
        ("VERDICT: maybe", None),
        ("No verdict here.", None),
        (None, None),
    ],
)
def test_the_verdict_is_the_replys_last_verdict_line(
    reply: str | None, verdict: Verdict | None
) -> None:
    assert parse_verdict(reply) is verdict


def test_an_output_renders_text_fields_as_written() -> None:
    assert render_output({"memory": "a\nb", "tags": ["x"]}) == (
        '### memory\n\na\nb\n\n### tags\n\n[\n "x"\n]'
    )


def test_a_reviews_findings_render_as_the_reviewer_wrote_them() -> None:
    rendered = render_output({"learnings": [{"insight": "Stop moved 104 → 101; cost ≥ $41."}]})

    assert "Stop moved 104 → 101; cost ≥ $41." in rendered


@pytest.mark.parametrize("role", [AgentRole.LIGHT_DREAMER, AgentRole.DREAMER, AgentRole.SUMMARIZE])
def test_each_judged_role_has_a_rubric(role: AgentRole) -> None:
    assert judge.rubric(role).strip()


def _record(scenario_id: str, arm: str, result: dict[str, Any] | None) -> TrialRecord:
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
        outcome=TrialOutput(run_id="r"),
        run=run,
    )


def _bundles(root: Path, *ids: str) -> dict[str, Bundle]:
    bundles = {}
    for scenario_id in ids:
        bundle = Bundle(
            root / scenario_id,
            make_scenario(run_id=scenario_id, session_id="s1", cycle_id="c", as_of=NOW, role=ROLE),
        )
        bundle.root.mkdir(parents=True)
        bundle.prompt.write_text(format_stored_prompt("Role rules.", f"Situation {scenario_id}."))
        bundles[scenario_id] = bundle
    return bundles


async def test_both_orders_must_agree_for_a_win(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rubrics = tmp_path / "rubrics"
    rubrics.mkdir()
    (rubrics / f"{ROLE}.md").write_text("Prefer the sharper memory.")
    monkeypatch.setattr(judge, "RUBRICS_DIR", rubrics)
    records = [
        # s1: head is sharper; s2: identical, so only position decides; s3: a tie.
        _record("s1", "head", {"memory": "sharp"}),
        _record("s1", "cand", {"memory": "dull"}),
        _record("s2", "head", {"memory": "same"}),
        _record("s2", "cand", {"memory": "same"}),
        _record("s3", "head", {"memory": "even"}),
        _record("s3", "cand", {"memory": "even too"}),
        # Unjudged: one arm produced nothing.
        _record("s4", "head", {"memory": "sharp"}),
        _record("s4", "cand", None),
    ]
    prompts: list[str] = []

    async def complete(prompt: str, workdir: Path) -> str | None:
        prompts.append(prompt)
        x = prompt.split("<output_x>")[1].split("</output_x>")[0]
        if "even" in x:
            return "VERDICT: TIE"
        return "VERDICT: X" if "sharp" in x or "same" in x else "VERDICT: Y"

    judgments = await judge_arms(
        ROLE,
        records,
        _bundles(tmp_path / "b", "s1", "s2", "s3", "s4"),
        "head",
        "cand",
        complete,
        tmp_path / "work",
        concurrency=2,
    )

    assert [(j.scenario_id, j.winner, j.consistent) for j in judgments] == [
        ("s1", "head", True),
        ("s2", None, False),
        ("s3", None, True),
    ]
    assert len(prompts) == 6
    assert all("Prefer the sharper memory." in p for p in prompts)
    # The situation is prod's user prompt; the role's own rules stay out.
    assert "Situation s1." in prompts[0] and "Role rules." not in prompts[0]
    summary = summarize("head", "cand", judgments)
    assert (summary.wins, summary.ties, summary.splits, summary.failed) == ((1, 0), 1, 1, 0)


async def test_judging_takes_up_where_a_stopped_run_left_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A call that gets no reply ends the run; what was judged is kept, and the
    next run judges the rest."""
    monkeypatch.setattr(judge, "RUBRICS_DIR", tmp_path)
    (tmp_path / f"{ROLE}.md").write_text("Prefer the sharper memory.")
    records = [
        _record(s, arm, {"memory": f"{s} {arm}"}) for s in ("s1", "s2", "s3") for arm in "ab"
    ]
    bundles = _bundles(tmp_path / "b", "s1", "s2", "s3")
    kept: list[Judgment] = []
    answering = False

    async def complete(prompt: str, workdir: Path) -> str | None:
        return "VERDICT: X" if answering or "s1" in prompt else None

    with pytest.raises(JudgeError, match="The judge got no reply on s2"):
        await judge_arms(ROLE, records, bundles, "a", "b", complete, tmp_path / "w", 1, kept.append)
    assert [j.scenario_id for j in kept] == ["s1"]

    answering = True
    rest = await judge_arms(
        ROLE, records, bundles, "a", "b", complete, tmp_path / "w2", 1, kept.append, {"s1"}
    )

    assert [j.scenario_id for j in rest] == ["s2", "s3"]
    assert [j.scenario_id for j in kept] == ["s1", "s2", "s3"]


_LEDGER = """**Labels**

X1 | instruction: appended | direction: tighten | supported: yes | match: Y2 | exits: NVDA, MSFT
`X2 | instruction: none | direction: neutral | supported: no | match: none | one case as a habit`
**Y1** | **instruction**: main | direction: Loosen | supported: yes | match: assessment | a floor
Y2 | instruction: appended | direction: mixed | supported: yes | match: X1, X2 | exits late
Y2 | instruction: main | direction: tighten | supported: yes | match: X1 | on a second look

X leads on evidence. VERDICT: X"""


def test_a_ledger_gives_each_finding_its_labels() -> None:
    ledger = parse_ledger(_LEDGER)

    assert ledger["X"] == {
        1: {"instruction": "appended", "direction": "tighten", "supported": "yes", "match": "y2"},
        2: {"instruction": "none", "direction": "neutral", "supported": "no", "match": "none"},
    }
    # Markdown around a line or a label is dropped; a finding listed again is replaced.
    assert ledger["Y"][1] == {
        "instruction": "main",
        "direction": "loosen",
        "supported": "yes",
        "match": "assessment",
    }
    assert ledger["Y"][2]["direction"] == "tighten" and ledger["Y"][2]["match"] == "x1"
    assert parse_ledger("No ledger here.\nVERDICT: TIE") == {"X": {}, "Y": {}}


def test_labels_are_counted_for_the_arm_that_wrote_the_finding() -> None:
    a_shown_first = (
        "X1 | instruction: appended | match: Y1 | a's\nY1 | instruction: none | match: none | b's"
    )
    b_shown_first = (
        "X1 | instruction: none | match: none | b's\nY1 | instruction: main | match: X1 | a's"
    )
    judgment = Judgment(
        scenario_id="s",
        first="a",
        second="b",
        first_as_x=Verdict.X,
        first_as_y=Verdict.Y,
        replies=(a_shown_first, b_shown_first),
    )

    counts = label_counts([judgment])

    assert counts["a"]["instruction"] == {"appended": 1, "main": 1}
    assert counts["b"]["instruction"] == {"none": 2}
    # A match is counted by its kind, not by which finding it names.
    assert counts["a"]["match"] == {"a finding": 2} and counts["b"]["match"] == {"none": 2}


async def test_a_role_without_a_rubric_is_not_judged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(judge, "RUBRICS_DIR", tmp_path)

    async def complete(prompt: str, workdir: Path) -> str | None:
        raise AssertionError

    with pytest.raises(JudgeError, match="No rubric for light_dreamer"):
        await judge_arms(ROLE, [], {}, "a", "b", complete, tmp_path / "w", concurrency=1)


def test_a_failed_call_counts_as_failed_not_as_a_split() -> None:
    judgments = [
        Judgment(
            scenario_id="s",
            first="a",
            second="b",
            first_as_x=Verdict.X,
            first_as_y=None,
            replies=("VERDICT: X", ""),
        )
    ]

    summary = summarize("a", "b", judgments)

    assert (summary.wins, summary.splits, summary.failed, summary.p_value) == ((0, 0), 0, 1, 1.0)

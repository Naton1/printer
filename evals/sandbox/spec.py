"""The contract between the eval harness and a trial: what to run, what came back."""

from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, model_validator

from printer.support.types import AgentHarnessType, AgentRole, TradingMode


class ArmModel(BaseModel):
    """The model an arm runs the role on."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    harness: AgentHarnessType
    model: str
    effort: str


class TrialSpec(BaseModel):
    """One role run at one instant, on one arm's code and model."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    version: Literal[4] = 4
    role: AgentRole
    session_id: str
    # The cycle the replayed run belonged to.
    cycle_id: str
    strategy: str
    # The strategies tree the replayed run used, or an arm's own to test a mandate.
    strategies: Path
    trading_mode: TradingMode
    now: datetime
    # The arm's own copy of the session slice; the trial writes its run into it.
    store: Path
    model: ArmModel
    # The scenario's bundle, for a role whose input is more than the slice.
    inputs: Path


# A summarize scenario's input: the PDF, re-fetched at capture, and the call that read it.
DOCUMENT_FILE = "document.pdf"
FETCH_FILE = "fetch.json"


class FetchRequest(BaseModel):
    """The fetch_webpage call a summarize scenario replays."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    url: str
    query: str


class Skip(StrEnum):
    """Why the arm's own gate kept the role from running."""

    # The session's state doesn't call for the role.
    NOT_DUE = "not_due"
    # The screen's gate went straight to a review.
    FORCED_REVIEW = "forced_review"


class TrialOutput(BaseModel):
    """What a finished trial reports: the run it recorded in the trial store,
    or why the role didn't run. The reads of what an arm on another commit wrote
    ignore fields this one doesn't know."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str | None = None
    error_type: str = ""
    skipped: Skip | None = None
    # The time the role was given, for a role whose budget is the rest of its sleep.
    timeout_seconds: float | None = None
    # What the trial's sign-in showed when it wasn't serving at the end.
    sign_in_down: Literal["capped", "refused"] | None = None

    @model_validator(mode="after")
    def _ran_or_skipped(self) -> Self:
        if (self.run_id is None) == (self.skipped is None):
            msg = "A trial either ran the role or skipped it"
            raise ValueError(msg)
        return self

"""Tests for the unified background task registry + MCP tools."""

from __future__ import annotations

import asyncio
import json
from typing import TYPE_CHECKING, Any

import pytest
from fastmcp.exceptions import ToolError

if TYPE_CHECKING:
    from printer.mcp.run_context import AgentRunContext

from printer.support.task_registry import (
    BackgroundTaskRegistry,
    TaskHandle,
)
from printer.support.types import AgentHarnessType

# ── Registry semantics ──────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_register_and_get() -> None:
    reg = BackgroundTaskRegistry()
    task = asyncio.create_task(asyncio.sleep(10))
    h = TaskHandle(
        task_id="t1",
        owner_id="r1",
        session_id="r1",
        task=task,
        spawned_at=0.0,
        subagent_name="researcher",
    )
    reg.register(h)
    assert reg.get("t1") is h
    assert reg.get("missing") is None
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_register_duplicate_raises() -> None:
    reg = BackgroundTaskRegistry()
    task = asyncio.create_task(asyncio.sleep(10))
    h = TaskHandle(
        task_id="t1",
        owner_id="r1",
        session_id="r1",
        task=task,
        spawned_at=0.0,
        subagent_name="researcher",
    )
    reg.register(h)
    with pytest.raises(ValueError, match="already registered"):
        reg.register(h)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_cancel_owner_tasks_filters_by_owner() -> None:
    """Regression guard for the session_id-cross-cancellation footgun:
    cancel_owner_tasks(owner_id=A) must only kill A's task, leaving B's alive.
    """
    reg = BackgroundTaskRegistry()
    t_a = asyncio.create_task(asyncio.sleep(10))
    t_b = asyncio.create_task(asyncio.sleep(10))
    for task_id, owner, task in (("a-runner", "A", t_a), ("b-runner", "B", t_b)):
        reg.register(
            TaskHandle(
                task_id=task_id,
                owner_id=owner,
                session_id=owner,
                task=task,
                spawned_at=0.0,
                subagent_name="researcher",
            )
        )

    await reg.cancel_owner_tasks("A")

    assert t_a.cancelled()
    assert not t_b.cancelled()
    assert reg.get("a-runner") is None  # cleaned up
    assert reg.get("b-runner") is not None

    # Cleanup remaining tasks.
    t_b.cancel()
    await asyncio.gather(t_b, return_exceptions=True)


@pytest.mark.asyncio
async def test_shutdown_cancels_every_task() -> None:
    reg = BackgroundTaskRegistry()
    t1 = asyncio.create_task(asyncio.sleep(10))
    t2 = asyncio.create_task(asyncio.sleep(10))
    for task_id, owner, task in (("x", "A", t1), ("y", "B", t2)):
        reg.register(
            TaskHandle(
                task_id=task_id,
                owner_id=owner,
                session_id=owner,
                task=task,
                spawned_at=0.0,
                subagent_name="researcher",
            )
        )
    await reg.shutdown()
    assert t1.cancelled()
    assert t2.cancelled()
    assert reg.get("x") is None
    assert reg.get("y") is None


# ── task_status MCP tool ─────────────────────────────────────────────────────
#
# These tests are integration-flavored: they exercise task_status against a
# real TrackingStore via the existing test fixture, but stub the MCP context
# so we don't need a running HTTP server.


from types import SimpleNamespace  # noqa: E402

from printer.mcp.tools.meta import background_tasks as bg_tasks_module  # noqa: E402


class _Ctx:
    def __init__(self, lifespan: Any) -> None:
        self.lifespan_context = lifespan


def _stub_session(monkeypatch: pytest.MonkeyPatch, session_id: str) -> None:
    parent = SimpleNamespace(session_id=session_id)
    monkeypatch.setattr(bg_tasks_module, "resolve_run_context_from_request", lambda _reg: parent)


def _make_lifespan(tracking_store: Any) -> Any:
    from printer.mcp.run_context import RunContextRegistry
    from printer.mcp.state import UnifiedResources

    return UnifiedResources(
        settings=type("S", (), {})(),  # unused
        tracker=tracking_store,
        virtual_book=tracking_store.virtual_book,
        registry=RunContextRegistry(),
        mcp_http_url="http://x/",
    )


@pytest.mark.asyncio
async def test_task_status_unknown_id_raises_tool_error(
    tracking_store: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    lifespan = _make_lifespan(tracking_store)
    _stub_session(monkeypatch, "s1")
    fn = bg_tasks_module.task_status
    with pytest.raises(ToolError, match="not found or expired"):
        await fn(task_id="bogus", ctx=_Ctx(lifespan), wait_seconds=0)


@pytest.mark.asyncio
async def test_task_status_subagent_running_then_completed_via_handle(
    tracking_store: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SUBAGENT path reads from in-memory Task. Verifies status transitions."""
    lifespan = _make_lifespan(tracking_store)
    _stub_session(monkeypatch, "s1")

    finish = asyncio.Event()

    async def _child() -> str:
        await finish.wait()
        return json.dumps({"answer": "42"})

    task = asyncio.create_task(_child())
    handle = TaskHandle(
        task_id="bg_test",
        owner_id="s1",
        session_id="s1",
        task=task,
        spawned_at=0.0,
        subagent_name="researcher",
    )
    lifespan.background_tasks.register(handle)

    fn = bg_tasks_module.task_status

    # Initial poll: still running.
    res = await fn(task_id="bg_test", ctx=_Ctx(lifespan), wait_seconds=0)
    assert res.status == "running"
    assert res.kind == "subagent"

    # Let the child finish; next poll sees completed with parsed dict result.
    finish.set()
    await task
    res = await fn(task_id="bg_test", ctx=_Ctx(lifespan), wait_seconds=0)
    assert res.status == "completed"
    assert res.result == {"answer": "42"}


def _subagent_handle(
    task_id: str, task: asyncio.Task[Any], subagent_name: str, *, owner_id: str = "s1"
) -> TaskHandle:
    return TaskHandle(
        task_id=task_id,
        owner_id=owner_id,
        session_id="s1",
        task=task,
        spawned_at=0.0,
        subagent_name=subagent_name,
    )


@pytest.mark.asyncio
async def test_task_status_running_subagent_reports_activity(
    tracking_store: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A running subagent's status carries its own handle's liveness record."""
    lifespan = _make_lifespan(tracking_store)
    _stub_session(monkeypatch, "s1")

    forever = asyncio.Event()

    async def _child() -> str:
        await forever.wait()
        return "done"

    task = asyncio.create_task(_child())
    handle = _subagent_handle("bg_act", task, "stock_analyst")
    lifespan.background_tasks.register(handle)
    handle.activity.tool_calls = 3
    handle.activity.touch()

    fn = bg_tasks_module.task_status
    res = await fn(task_id="bg_act", ctx=_Ctx(lifespan), wait_seconds=0)
    assert res.status == "running"
    assert res.tool_calls_made == 3
    assert res.seconds_since_last_activity is not None
    assert 0.0 <= res.seconds_since_last_activity < 5.0

    # Nothing stamped yet: count 0, quiet time measured from launch.
    fresh = asyncio.create_task(_child())
    lifespan.background_tasks.register(_subagent_handle("bg_quiet", fresh, "stock_finder"))
    res = await fn(task_id="bg_quiet", ctx=_Ctx(lifespan), wait_seconds=0)
    assert res.tool_calls_made == 0
    assert res.seconds_since_last_activity is not None

    forever.set()
    await task
    await fresh
    # Completed tasks don't carry activity fields.
    res = await fn(task_id="bg_act", ctx=_Ctx(lifespan), wait_seconds=0)
    assert res.status == "completed"
    assert res.tool_calls_made is None
    assert res.seconds_since_last_activity is None


@pytest.mark.asyncio
async def test_task_status_quiet_time_grows_without_activity(
    tracking_store: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    lifespan = _make_lifespan(tracking_store)
    _stub_session(monkeypatch, "s1")
    task = asyncio.create_task(asyncio.sleep(10))
    handle = _subagent_handle("bg_idle", task, "stock_analyst")
    lifespan.background_tasks.register(handle)
    handle.activity.last_at -= 200

    res = await bg_tasks_module.task_status(task_id="bg_idle", ctx=_Ctx(lifespan), wait_seconds=0)

    assert res.seconds_since_last_activity == pytest.approx(200, abs=1)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_kill_task_cancels_running_subagent(
    tracking_store: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    lifespan = _make_lifespan(tracking_store)
    _stub_session(monkeypatch, "s1")

    task = asyncio.create_task(asyncio.sleep(10))
    handle = TaskHandle(
        task_id="bg_kill",
        owner_id="s1",
        session_id="s1",
        task=task,
        spawned_at=0.0,
        subagent_name="researcher",
    )
    lifespan.background_tasks.register(handle)

    fn = bg_tasks_module.kill_task
    res = await fn(task_id="bg_kill", ctx=_Ctx(lifespan))

    assert res.killed is True
    assert res.was_status == "running"
    await asyncio.gather(task, return_exceptions=True)
    assert task.cancelled()


@pytest.mark.asyncio
async def test_kill_task_already_completed_returns_killed_false(
    tracking_store: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    lifespan = _make_lifespan(tracking_store)
    _stub_session(monkeypatch, "s1")

    async def _quick() -> str:
        return "done"

    task = asyncio.create_task(_quick())
    await task
    handle = TaskHandle(
        task_id="bg_done",
        owner_id="s1",
        session_id="s1",
        task=task,
        spawned_at=0.0,
        subagent_name="researcher",
    )
    lifespan.background_tasks.register(handle)

    fn = bg_tasks_module.kill_task
    res = await fn(task_id="bg_done", ctx=_Ctx(lifespan))

    assert res.killed is False
    assert res.was_status == "completed"


@pytest.mark.asyncio
async def test_task_status_subagent_blocks_cross_session_owner(
    tracking_store: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SUBAGENT polling rejects task_ids whose session_id is a different session,
    so a custom-harness session for any role cannot reach into another session's
    background tasks.
    """
    lifespan = _make_lifespan(tracking_store)
    _stub_session(monkeypatch, "caller_sess")

    task = asyncio.create_task(asyncio.sleep(10))
    handle = TaskHandle(
        task_id="bg_other_owner",
        owner_id="other_runner",
        session_id="other_sess",
        task=task,
        spawned_at=0.0,
        subagent_name="researcher",
    )
    lifespan.background_tasks.register(handle)

    fn = bg_tasks_module.task_status
    with pytest.raises(ToolError, match="does not belong to this session"):
        await fn(task_id="bg_other_owner", ctx=_Ctx(lifespan), wait_seconds=0)

    task.cancel()
    await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_kill_task_subagent_blocks_cross_session_owner(
    tracking_store: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """kill_task on a SUBAGENT owned by another session must refuse and not cancel."""
    lifespan = _make_lifespan(tracking_store)
    _stub_session(monkeypatch, "caller_sess")

    task = asyncio.create_task(asyncio.sleep(10))
    handle = TaskHandle(
        task_id="bg_other_owner_kill",
        owner_id="other_runner",
        session_id="other_sess",
        task=task,
        spawned_at=0.0,
        subagent_name="researcher",
    )
    lifespan.background_tasks.register(handle)

    fn = bg_tasks_module.kill_task
    with pytest.raises(ToolError, match="does not belong to this session"):
        await fn(task_id="bg_other_owner_kill", ctx=_Ctx(lifespan))
    assert not task.cancelled(), "rejected kill must not cancel the task"

    task.cancel()
    await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_task_status_subagent_child_runner_owner_pollable_via_session(
    tracking_store: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A bg task spawned by a child subagent runner has a random owner_id but the
    parent session's session_id — any bearer of that session can poll and kill it."""
    lifespan = _make_lifespan(tracking_store)
    _stub_session(monkeypatch, "s1")

    task = asyncio.create_task(asyncio.sleep(10))
    lifespan.background_tasks.register(
        TaskHandle(
            task_id="bg_nested",
            owner_id="child-runner-rand",
            session_id="s1",
            task=task,
            spawned_at=0.0,
            subagent_name="researcher",
        )
    )

    status_fn = bg_tasks_module.task_status
    res = await status_fn(task_id="bg_nested", ctx=_Ctx(lifespan), wait_seconds=0)
    assert res.status == "running"

    kill_fn = bg_tasks_module.kill_task
    killed = await kill_fn(task_id="bg_nested", ctx=_Ctx(lifespan))
    assert killed.killed is True
    await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_task_status_subagent_failed_child_surfaces_error(
    tracking_store: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A task body that raises resolves as failed with the exception text —
    the agent must never see a failed child as completed/result=null."""
    lifespan = _make_lifespan(tracking_store)
    _stub_session(monkeypatch, "s1")

    from printer.harnesses.custom.runner import SubagentTaskError

    async def _fails() -> str:
        raise SubagentTaskError("provider_error: connection reset")

    task = asyncio.create_task(_fails())
    await asyncio.gather(task, return_exceptions=True)
    lifespan.background_tasks.register(
        TaskHandle(
            task_id="bg_failed_child",
            owner_id="s1",
            session_id="s1",
            task=task,
            spawned_at=0.0,
            subagent_name="researcher",
        )
    )

    fn = bg_tasks_module.task_status
    res = await fn(task_id="bg_failed_child", ctx=_Ctx(lifespan), wait_seconds=0)
    assert res.status == "failed"
    assert res.error == "SubagentTaskError: provider_error: connection reset"
    assert res.result is None


@pytest.mark.asyncio
async def test_task_status_elapsed_frozen_after_completion(
    tracking_store: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """elapsed_seconds reflects actual runtime, not time-of-poll, and
    completed_at is stamped — a poll long after completion must not inflate it."""
    import time as time_module

    lifespan = _make_lifespan(tracking_store)
    _stub_session(monkeypatch, "s1")

    async def _quick() -> str:
        return "done"

    task = asyncio.create_task(_quick())
    lifespan.background_tasks.register(
        TaskHandle(
            task_id="bg_frozen",
            owner_id="s1",
            session_id="s1",
            task=task,
            spawned_at=time_module.monotonic(),
            subagent_name="researcher",
        )
    )
    await task
    await asyncio.sleep(0)  # let the done callback stamp finished_at

    fn = bg_tasks_module.task_status
    first = await fn(task_id="bg_frozen", ctx=_Ctx(lifespan), wait_seconds=0)
    second = await fn(task_id="bg_frozen", ctx=_Ctx(lifespan), wait_seconds=0)

    assert first.status == "completed"
    assert first.completed_at is not None
    # Poll-time elapsed would differ between the two calls; frozen elapsed doesn't.
    assert second.elapsed_seconds == first.elapsed_seconds
    assert first.elapsed_seconds < 1.0


@pytest.mark.asyncio
async def test_task_status_subagent_open_to_non_agent_role() -> None:
    """The role tag was removed from task_status/kill_task — verify a non-AGENT
    custom-harness session is no longer hidden by the role gate.

    can_run_context_call must return True for a WATCHER session on a custom harness
    asking about a tool whose tags are just (BACKGROUND_TASKS_TAG,).
    """
    from decimal import Decimal

    from printer.config import RiskLimits, Settings
    from printer.mcp.auth import BACKGROUND_TASKS_TAG, can_run_context_call
    from printer.mcp.run_context import AgentRunContext, StrategyToolFilters
    from printer.support.types import AgentHarnessType, AgentRole

    settings = Settings()
    sess = AgentRunContext(
        cycle_id="c1",
        session_id="s1",
        strategy_name="strat",
        read_only=False,
        risk_overrides=RiskLimits(),
        unrestricted=False,
        capital_allocation=Decimal("1000"),
        harness=AgentHarnessType.CUSTOM_OPENAI,
        model="claude-opus-4-7",
        effort="medium",
        role=AgentRole.WATCHER,
        strategy_tools=StrategyToolFilters(),
    )
    assert can_run_context_call(
        sess,
        settings,
        tool_name="task_status",
        tool_tags=frozenset({BACKGROUND_TASKS_TAG}),
        read_only_hint=True,
    )
    assert can_run_context_call(
        sess,
        settings,
        tool_name="kill_task",
        tool_tags=frozenset({BACKGROUND_TASKS_TAG}),
        read_only_hint=True,
    )


# ── AgentRunner notification injection ──────────────────────────────────────


def _notice_runner(tmp_path: Any, reg: BackgroundTaskRegistry) -> Any:
    from printer.harnesses.custom.runner import AgentRunner
    from tests.agent_fakes import FakeMCPClient, RecordingSink, ScriptedProvider

    return AgentRunner(
        provider=ScriptedProvider(),
        mcp_client=FakeMCPClient(),  # type: ignore[arg-type]
        sink=RecordingSink(),
        workspace=tmp_path,
        system_prompt="",
        user_prompt="x",
        background_tasks=reg,
        session_scope="sess-1",
    )


async def _finished(result: str = "", *, error: BaseException | None = None) -> asyncio.Task[Any]:
    async def _body() -> str:
        if error is not None:
            raise error
        return result

    task = asyncio.create_task(_body())
    await asyncio.gather(task, return_exceptions=True)
    return task


@pytest.mark.asyncio
async def test_runner_notifies_completed_subagent_once(tmp_path: Any) -> None:
    """Completed subagent task surfaces as a status-only <task-completed/> in the
    next turn, and only once across multiple notification checks."""
    reg = BackgroundTaskRegistry()
    runner = _notice_runner(tmp_path, reg)
    task = await _finished("the report")
    reg.register(_subagent_handle("bg_a", task, "researcher", owner_id=runner._task_owner))

    text = runner._collect_completed_task_notifications()
    assert text == '<task-completed task_id="bg_a" kind="subagent" status="completed" />'

    # Second call: already notified, returns empty.
    assert runner._collect_completed_task_notifications() == ""


@pytest.mark.asyncio
async def test_runner_doesnt_notify_other_runners_tasks(tmp_path: Any) -> None:
    """Tasks owned by another runner — even one sharing the session — are invisible."""
    reg = BackgroundTaskRegistry()
    runner = _notice_runner(tmp_path, reg)
    other = _notice_runner(tmp_path, reg)
    reg.register(
        _subagent_handle("bg_other", await _finished("x"), "researcher", owner_id=other._task_owner)
    )

    assert runner._collect_completed_task_notifications() == ""


@pytest.mark.asyncio
async def test_runner_notifies_failed_and_cancelled_status(tmp_path: Any) -> None:
    """Failed and cancelled tasks surface with the correct status string."""
    reg = BackgroundTaskRegistry()
    runner = _notice_runner(tmp_path, reg)
    reg.register(
        _subagent_handle(
            "bg_fail",
            await _finished(error=RuntimeError("boom")),
            "researcher",
            owner_id=runner._task_owner,
        )
    )
    cancelled = asyncio.create_task(asyncio.sleep(10))
    cancelled.cancel()
    await asyncio.gather(cancelled, return_exceptions=True)
    reg.register(
        _subagent_handle("bg_cancel", cancelled, "researcher", owner_id=runner._task_owner)
    )

    text = runner._collect_completed_task_notifications()
    assert 'task_id="bg_fail" kind="subagent" status="failed"' in text
    assert 'task_id="bg_cancel" kind="subagent" status="cancelled"' in text


@pytest.mark.asyncio
async def test_runner_batches_multiple_completions_in_one_injection(tmp_path: Any) -> None:
    """Multiple finished tasks appear together in one synthetic message."""
    reg = BackgroundTaskRegistry()
    runner = _notice_runner(tmp_path, reg)
    for i in range(3):
        reg.register(
            _subagent_handle(
                f"bg_{i}", await _finished(), "researcher", owner_id=runner._task_owner
            )
        )

    lines = runner._collect_completed_task_notifications().split("\n")
    assert len(lines) == 3
    for i in range(3):
        assert any(f'task_id="bg_{i}"' in line for line in lines)


@pytest.mark.asyncio
async def test_runner_notification_returns_empty_for_in_progress_tasks(tmp_path: Any) -> None:
    """Tasks still running don't get notified yet."""
    reg = BackgroundTaskRegistry()
    runner = _notice_runner(tmp_path, reg)
    long_task = asyncio.create_task(asyncio.sleep(10))
    reg.register(
        _subagent_handle("bg_running", long_task, "researcher", owner_id=runner._task_owner)
    )

    assert runner._collect_completed_task_notifications() == ""

    long_task.cancel()
    await asyncio.gather(long_task, return_exceptions=True)


# ── ensure_task_tools_allowed ───────────────────────────────────────────────


def _restricted_custom_context(**overrides: Any) -> AgentRunContext:
    from tests.helpers import make_run_context

    defaults: dict[str, Any] = {
        "harness": AgentHarnessType.CUSTOM_OPENAI,
        "only_these_tools": ("get_notes", "get_cycle_events"),
    }
    return make_run_context(**{**defaults, **overrides})


def test_ensure_task_tools_appends_for_custom_with_subagents() -> None:
    from printer.mcp.tools.meta.background_tasks import ensure_task_tools_allowed

    out = ensure_task_tools_allowed(_restricted_custom_context(), has_subagents=True)
    assert "task_status" in out.only_these_tools
    assert "kill_task" in out.only_these_tools
    assert "get_notes" in out.only_these_tools


@pytest.mark.parametrize(
    ("overrides", "has_subagents"),
    [
        pytest.param({}, False, id="no-subagents"),
        pytest.param({"harness": AgentHarnessType.CLAUDE_AGENT_SDK}, True, id="non-custom-harness"),
        pytest.param({"only_these_tools": ()}, True, id="open-allowlist"),
        pytest.param(
            {"only_these_tools": ("get_notes", "task_status", "kill_task")},
            True,
            id="already-present",
        ),
    ],
)
def test_ensure_task_tools_noop(overrides: dict[str, Any], has_subagents: bool) -> None:
    """Every no-op branch returns the identical context object."""
    from printer.mcp.tools.meta.background_tasks import ensure_task_tools_allowed

    session = _restricted_custom_context(**overrides)
    assert ensure_task_tools_allowed(session, has_subagents=has_subagents) is session


def test_dreamer_allowlist_reaches_task_status_after_transform() -> None:
    """DREAMER_TOOLS omits task_status, so without the transform a
    custom-harness dream waiting on background validators has no wait
    primitive and busy-waits on cheap reads. The transform must make
    task_status reachable through the real auth check."""
    from printer.config import Settings
    from printer.mcp.auth import BACKGROUND_TASKS_TAG, can_run_context_call
    from printer.mcp.tools.common import DREAMER_TOOLS
    from printer.mcp.tools.meta.background_tasks import ensure_task_tools_allowed
    from printer.support.types import AgentRole

    settings = Settings()
    dreamer = _restricted_custom_context(role=AgentRole.DREAMER, only_these_tools=DREAMER_TOOLS)

    def callable_(ctx: AgentRunContext) -> bool:
        return can_run_context_call(
            ctx,
            settings,
            tool_name="task_status",
            tool_tags=frozenset({BACKGROUND_TASKS_TAG}),
            read_only_hint=True,
        )

    assert not callable_(dreamer)  # the gap that caused the busy-wait
    assert callable_(ensure_task_tools_allowed(dreamer, has_subagents=True))


@pytest.mark.asyncio
async def test_dreamer_task_status_visible_end_to_end() -> None:
    """Composed visibility against the real tool catalog: the transformed
    custom-harness dreamer sees task_status but not kill_task (read-only
    context hides the delete tool); a claude_agent_sdk dreamer, where the transform
    no-ops, sees neither."""
    from pathlib import Path

    from printer.mcp.auth import compute_run_context_tools
    from printer.mcp.tools.common import DREAMER_TOOLS
    from printer.mcp.tools.meta.background_tasks import ensure_task_tools_allowed
    from printer.support.types import AgentRole
    from printer.tracking.store import TrackingStore
    from tests.helpers import make_populated_registry, make_settings

    store = await TrackingStore.create(db_path=Path(":memory:"))
    try:
        settings = make_settings()
        registry = await make_populated_registry(settings=settings, store=store)

        custom = ensure_task_tools_allowed(
            _restricted_custom_context(role=AgentRole.DREAMER, only_these_tools=DREAMER_TOOLS),
            has_subagents=True,
        )
        cc = ensure_task_tools_allowed(
            _restricted_custom_context(
                role=AgentRole.DREAMER,
                harness=AgentHarnessType.CLAUDE_AGENT_SDK,
                only_these_tools=DREAMER_TOOLS,
            ),
            has_subagents=True,
        )
        custom_visible = set(compute_run_context_tools(registry, custom, settings))
        cc_visible = set(compute_run_context_tools(registry, cc, settings))

        assert "task_status" in custom_visible
        assert "kill_task" not in custom_visible
        assert "task_status" not in cc_visible
    finally:
        await store.close()

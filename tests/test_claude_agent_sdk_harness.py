"""Tests for the Claude Code SDK harness."""

import asyncio
import json
from collections.abc import Callable
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import structlog
from pydantic import SecretStr

from printer.harnesses.base import AgentResult
from printer.harnesses.claude_agent_sdk import (
    _CLI_PATH_ENV,
    _MAX_TURNS,
    ClaudeAgentSdkHarness,
    ResolvedCli,
    _contained_sends,
    _parse_version,
    _resolve_agent_label,
    _usage_metadata,
    resolve_cli,
)
from printer.harnesses.claude_common import (
    ALWAYS_DISALLOWED as _ALWAYS_DISALLOWED,
)
from printer.harnesses.claude_common import (
    RESTRICTED_DISALLOWED,
    SESSION_ISOLATION_SETTINGS,
    ModelTally,
    UsageLedger,
    bundled_cli_path,
    estimate_claude_cost,
)
from printer.harnesses.models import CycleReport
from printer.support import paths
from printer.support.credentials import Credential, Credentials, UsageLimit
from printer.support.landlock_exec import POLICY_ENV
from printer.support.model_config import MIN_CLAUDE_CLI_VERSION
from printer.support.sandbox import SHIM, Spawn, agent_spawn
from printer.support.types import AgentRole, ToolAccess
from printer.tracking.models import (
    CycleEvent,
    ErrorEvent,
    EventType,
    ToolCallEvent,
    ToolResultEvent,
    split_metadata,
)
from printer.tracking.store import TrackingStore
from tests.agent_fakes import make_rate_limit_event, make_result_message, patch_sdk_client
from tests.helpers import (
    SAMPLE_MCP,
    SAMPLE_SESSION_ID,
    UNCONFINED,
    confined_settings,
    make_output_capture,
    make_run_context,
    make_settings,
    run_capped,
    run_served,
    sandbox_layout,
)


async def _run(harness: ClaudeAgentSdkHarness, prompt: str, output: Any) -> AgentResult:
    """A run on the sample MCP config, unconfined as in dev: harness tests that aren't
    about the sandbox."""
    return await harness.run(prompt, SAMPLE_MCP, SAMPLE_SESSION_ID, output=output, spawn=UNCONFINED)


def _emitted_events(sink: AsyncMock) -> list[CycleEvent]:
    """Reconstruct the list of CycleEvents emitted via ``sink.emit``."""
    return [c.args[0] for c in sink.emit.call_args_list if c.args]


def _events_with_parent(sink: AsyncMock, parent_id: str) -> list[CycleEvent]:
    return [e for e in _emitted_events(sink) if split_metadata(e)[2] == parent_id]


def _usage(inp: int, out: int, cache_read: int = 0, cache_write: int = 0) -> dict[str, int]:
    return {
        "input_tokens": inp,
        "output_tokens": out,
        "cache_read_input_tokens": cache_read,
        "cache_creation_input_tokens": cache_write,
    }


def _model_usage(
    model: str, inp: int, out: int, cache_read: int = 0, cache_write: int = 0
) -> dict[str, dict[str, int]]:
    return {
        model: {
            "inputTokens": inp,
            "outputTokens": out,
            "cacheReadInputTokens": cache_read,
            "cacheCreationInputTokens": cache_write,
        }
    }


def _make_task_started(task_id: str = "agent-1", task_type: str = "local_agent") -> Any:
    from claude_agent_sdk.types import TaskStartedMessage

    return TaskStartedMessage(
        subtype="task_started",
        data={},
        task_id=task_id,
        description=f"work {task_id}",
        uuid=f"u-{task_id}",
        session_id="sess-1",
        tool_use_id=f"tu-{task_id}",
        task_type=task_type,
    )


def _make_task_notification(
    task_id: str = "agent-1",
    status: str = "completed",
    summary: str = "done",
    output_file: str = "/nonexistent",
) -> Any:
    from claude_agent_sdk.types import TaskNotificationMessage

    return TaskNotificationMessage(
        subtype="task_notification",
        data={},
        task_id=task_id,
        status=status,
        output_file=output_file,
        summary=summary,
        uuid=f"n-{task_id}",
        session_id="sess-1",
        tool_use_id=f"tu-{task_id}",
    )


def _make_assistant_message(
    text: str = "thinking...",
    *,
    usage: dict[str, Any] | None = None,
    model: str = "test",
) -> Any:
    from claude_agent_sdk import AssistantMessage, TextBlock

    return AssistantMessage(
        content=[TextBlock(text=text)],
        model=model,
        parent_tool_use_id=None,
        error=None,
        usage=usage,
    )


def _make_assistant_message_with_error(
    error_type: str, *, parent_tool_use_id: str | None = None
) -> Any:
    from claude_agent_sdk import AssistantMessage

    return AssistantMessage(
        content=[],
        model="test",
        parent_tool_use_id=parent_tool_use_id,
        error=error_type,
    )


def _make_tool_call_message(tool_name: str = "get_quote") -> Any:
    from claude_agent_sdk import AssistantMessage, ToolUseBlock

    return AssistantMessage(
        content=[ToolUseBlock(id="tu-1", name=tool_name, input={"symbol": "AAPL"})],
        model="test",
        parent_tool_use_id=None,
        error=None,
    )


def _make_stream_event(event: dict[str, Any], parent_tool_use_id: str | None = None) -> Any:
    from claude_agent_sdk.types import StreamEvent

    return StreamEvent(
        uuid="test-uuid",
        session_id="test-session",
        event=event,
        parent_tool_use_id=parent_tool_use_id,
    )


def _make_system_message(subtype: str = "init", data: dict[str, Any] | None = None) -> Any:
    from claude_agent_sdk import SystemMessage

    return SystemMessage(subtype=subtype, data=data or {})


def _make_user_message_with_tool_result(
    tool_use_id: str = "tu-1",
    content: str = "result text",
    is_error: bool = False,
    parent_tool_use_id: str | None = None,
) -> Any:
    from claude_agent_sdk import ToolResultBlock, UserMessage

    return UserMessage(
        content=[ToolResultBlock(tool_use_id=tool_use_id, content=content, is_error=is_error)],
        uuid=None,
        parent_tool_use_id=parent_tool_use_id,
        tool_use_result=None,
    )


# ── Unit tests ────────────────────────────────────────────────────────────────


class TestResolveAgentLabel:
    def test_resolves_type_and_description(self) -> None:
        label = _resolve_agent_label(
            "Agent", {"subagent_type": "researcher", "description": "Check capex", "prompt": "..."}
        )
        assert label == "researcher: Check capex"

    def test_type_only_when_no_description(self) -> None:
        assert _resolve_agent_label("Agent", {"subagent_type": "researcher"}) == "researcher"

    def test_non_agent_name_unchanged(self) -> None:
        assert _resolve_agent_label("get_quote", {"subagent_type": "researcher"}) == "get_quote"

    def test_agent_without_subagent_type_unchanged(self) -> None:
        assert _resolve_agent_label("Agent", {"description": "no type"}) == "Agent"
        assert _resolve_agent_label("Agent", None) == "Agent"


# ── Harness tests ─────────────────────────────────────────────────────────────


class TestClaudeAgentSdkHarness:
    def test_default_model(self) -> None:
        harness = ClaudeAgentSdkHarness()
        assert harness.model == "claude-opus-5-6"

    def test_custom_model(self) -> None:
        harness = ClaudeAgentSdkHarness(model="sonnet")
        assert harness.model == "sonnet"

    def test_invalid_effort_rejected(self) -> None:
        with pytest.raises(ValueError, match="Invalid effort"):
            ClaudeAgentSdkHarness(effort="turbo")

    async def test_run_spawns_external_cli(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cli = tmp_path / "claude"
        cli.write_text("")
        monkeypatch.setenv(_CLI_PATH_ENV, str(cli))
        seen: dict[str, Any] = {}

        async def mock_query(prompt: str, options: Any) -> Any:
            seen["options"] = options
            yield make_result_message(result="done")

        probe = MagicMock(stdout="9.9.9 (Claude Code)\n")
        with (
            patch("printer.harnesses.claude_agent_sdk.subprocess.run", return_value=probe),
            patch_sdk_client(mock_query),
        ):
            await _run(ClaudeAgentSdkHarness(), "p", AsyncMock())

        assert seen["options"].cli_path == str(cli)

    async def test_run_uses_bundled_cli_by_default(self) -> None:
        seen: dict[str, Any] = {}

        async def mock_query(prompt: str, options: Any) -> Any:
            seen["options"] = options
            yield make_result_message(result="done")

        with patch_sdk_client(mock_query):
            await _run(ClaudeAgentSdkHarness(), "p", AsyncMock())

        assert seen["options"].cli_path == str(bundled_cli_path())

    async def test_successful_run(self) -> None:
        harness = ClaudeAgentSdkHarness()

        async def mock_query(prompt: str, options: Any) -> Any:
            yield _make_assistant_message("agent output")
            yield make_result_message(result="agent output")

        with patch_sdk_client(mock_query):
            result = await _run(harness, "test prompt", AsyncMock())

        assert result.exited_clean
        assert "agent output" in result.output
        assert result.structured_output is None

    async def test_sdk_error_captured(self) -> None:
        harness = ClaudeAgentSdkHarness()

        async def mock_query(prompt: str, options: Any) -> Any:
            raise RuntimeError("SDK connection failed")
            yield  # make it a generator

        with patch_sdk_client(mock_query):
            result = await _run(harness, "test prompt", AsyncMock())

        assert not result.exited_clean
        assert result.exit_code == 1
        assert "SDK connection failed" in result.error

    async def test_cli_error_result_names_the_reason(self) -> None:
        """A terminal error result arrives typed (``ResultError``) — the
        message carries the CLI's reason rather than a generic exit code."""
        from claude_agent_sdk import ResultError

        harness = ClaudeAgentSdkHarness()

        async def mock_query(prompt: str, options: Any) -> Any:
            raise ResultError(
                "Claude Code returned an error result: hit max turns",
                data={"subtype": "error_max_turns", "terminal_reason": "max_turns"},
                exit_code=1,
            )
            yield  # make it a generator

        with patch_sdk_client(mock_query):
            result = await _run(harness, "test prompt", AsyncMock())

        assert result.exit_code == 1
        assert result.error == (
            "Agent run aborted (max_turns): "
            "Claude Code returned an error result: hit max turns (exit code: 1)"
        )

    async def test_timeout_captured(self) -> None:
        harness = ClaudeAgentSdkHarness()

        async def mock_query(prompt: str, options: Any) -> Any:
            raise TimeoutError()
            yield  # make it a generator

        with patch_sdk_client(mock_query):
            result = await _run(harness, "test prompt", AsyncMock())

        assert result.exit_code == 1
        assert "timed out" in result.error

    async def test_on_output_receives_text_deltas(self) -> None:
        harness = ClaudeAgentSdkHarness()
        capture, received = make_output_capture()

        async def mock_query(prompt: str, options: Any) -> Any:
            yield _make_stream_event(
                {
                    "type": "content_block_start",
                    "content_block": {"type": "text"},
                }
            )
            yield _make_stream_event(
                {
                    "type": "content_block_delta",
                    "delta": {"type": "text_delta", "text": "hello "},
                }
            )
            yield _make_stream_event(
                {
                    "type": "content_block_delta",
                    "delta": {"type": "text_delta", "text": "world"},
                }
            )
            yield _make_stream_event({"type": "content_block_stop"})
            yield make_result_message()

        with patch_sdk_client(mock_query):
            await _run(harness, "test prompt", capture)

        combined = "".join(received)
        assert "hello world" in combined

    async def test_tool_call_events_forwarded(self) -> None:
        harness = ClaudeAgentSdkHarness()
        capture, received = make_output_capture()

        async def mock_query(prompt: str, options: Any) -> Any:
            yield _make_stream_event(
                {
                    "type": "content_block_start",
                    "content_block": {"type": "tool_use", "name": "get_quote", "id": "tu-1"},
                }
            )
            yield _make_stream_event(
                {
                    "type": "content_block_delta",
                    "delta": {"type": "input_json_delta", "partial_json": '{"symbol":"AAPL"}'},
                }
            )
            yield _make_stream_event({"type": "content_block_stop"})
            yield make_result_message()

        with patch_sdk_client(mock_query):
            await _run(harness, "test prompt", capture)

        assert any("get_quote" in text for text in received)  # block signal includes tool name

    async def test_nested_agent_spawn_label_resolved(self) -> None:
        """A nested Agent spawn (a subagent spawning its own subagent) arrives only as an
        AssistantMessage; its tool_call must carry the resolved '<type>: <description>'
        label, not the bare 'Agent' name (so the dashboard doesn't fall back to the raw id).
        """
        from claude_agent_sdk import AssistantMessage, ToolUseBlock

        harness = ClaudeAgentSdkHarness()
        output = AsyncMock()

        async def mock_query(prompt: str, options: Any) -> Any:
            yield AssistantMessage(
                content=[
                    ToolUseBlock(
                        id="toolu_nested",
                        name="Agent",
                        input={
                            "subagent_type": "general-purpose",
                            "description": "Hyperscaler capex check",
                            "prompt": "research the trajectory",
                        },
                    )
                ],
                model="test",
                parent_tool_use_id="toolu_parent_researcher",
                error=None,
            )
            yield make_result_message()

        with patch_sdk_client(mock_query):
            await _run(harness, "test prompt", output)

        nested = [
            e
            for e in _emitted_events(output)
            if isinstance(e, ToolCallEvent) and e.tool_call_id == "toolu_nested"
        ]
        assert nested, "expected a tool_call event for the nested Agent spawn"
        assert nested[0].tool_name == "general-purpose: Hyperscaler capex check"
        assert nested[0].parent_tool_use_id == "toolu_parent_researcher"

    async def test_thinking_summaries_requested(self) -> None:
        """Adaptive thinking with summarized display — newer models return
        thinking signature-only by default, which leaves the transcript's
        ThinkingEvents empty for every downstream reader."""
        harness = ClaudeAgentSdkHarness()
        captured_options: list[Any] = []

        async def mock_query(prompt: str, options: Any) -> Any:
            captured_options.append(options)
            yield make_result_message()

        with patch_sdk_client(mock_query):
            await _run(harness, "test prompt", AsyncMock())

        assert captured_options[0].thinking == {"type": "adaptive", "display": "summarized"}

    async def test_mcp_http_config_forwarded(self) -> None:
        """MCP HTTP config (url + headers) should be passed to SDK options."""
        harness = ClaudeAgentSdkHarness()
        captured_options: list[Any] = []

        async def mock_query(prompt: str, options: Any) -> Any:
            captured_options.append(options)
            yield make_result_message()

        with patch_sdk_client(mock_query):
            await _run(harness, "test prompt", AsyncMock())

        assert len(captured_options) == 1
        servers = captured_options[0].mcp_servers
        assert servers["trading"]["type"] == "http"
        assert "127.0.0.1" in servers["trading"]["url"]
        assert "Authorization" in servers["trading"]["headers"]

    async def test_isinstance_tool_use_block(self) -> None:
        """Verify tool calls from AssistantMessage are detected via isinstance."""
        harness = ClaudeAgentSdkHarness()

        async def mock_query(prompt: str, options: Any) -> Any:
            yield _make_tool_call_message("place_order")
            yield make_result_message(result="done")

        with patch_sdk_client(mock_query):
            result = await _run(harness, "test prompt", AsyncMock())

        assert result.exited_clean

    async def test_isinstance_tool_result_block(self) -> None:
        """Verify tool results from UserMessage are detected via isinstance."""
        harness = ClaudeAgentSdkHarness()

        async def mock_query(prompt: str, options: Any) -> Any:
            yield _make_user_message_with_tool_result("tu-1", "order placed", is_error=False)
            yield make_result_message(result="done")

        with patch_sdk_client(mock_query):
            result = await _run(harness, "test prompt", AsyncMock())

        assert result.exited_clean

    async def test_tool_result_forwarded_to_on_output(self) -> None:
        """Tool results should appear in the live output stream."""
        harness = ClaudeAgentSdkHarness()
        capture, received = make_output_capture()

        async def mock_query(prompt: str, options: Any) -> Any:
            yield _make_user_message_with_tool_result("tu-1", "order placed", is_error=False)
            yield make_result_message(result="done")

        with patch_sdk_client(mock_query):
            await _run(harness, "test prompt", capture)

        combined = "".join(received)
        assert "[block:tool_result]" in combined
        assert "order placed" in combined

    async def test_tool_error_forwarded_to_on_output(self) -> None:
        """Tool errors should appear with tool_error block signal."""
        harness = ClaudeAgentSdkHarness()
        capture, received = make_output_capture()

        async def mock_query(prompt: str, options: Any) -> Any:
            yield _make_user_message_with_tool_result("tu-1", "connection failed", is_error=True)
            yield make_result_message(result="done")

        with patch_sdk_client(mock_query):
            await _run(harness, "test prompt", capture)

        combined = "".join(received)
        assert "[block:tool_error]" in combined
        assert "connection failed" in combined

    async def test_large_tool_result_forwarded_in_full(self) -> None:
        """Tool results are forwarded in full (not truncated) for structured storage."""
        harness = ClaudeAgentSdkHarness()
        capture, received = make_output_capture()

        large_content = "x" * 1000

        async def mock_query(prompt: str, options: Any) -> Any:
            yield _make_user_message_with_tool_result("tu-1", large_content, is_error=False)
            yield make_result_message(result="done")

        with patch_sdk_client(mock_query):
            await _run(harness, "test prompt", capture)

        combined = "".join(received)
        assert large_content in combined  # full content, not truncated

    async def test_isinstance_system_message(self) -> None:
        """Verify SystemMessage init is detected via isinstance."""
        harness = ClaudeAgentSdkHarness()

        async def mock_query(prompt: str, options: Any) -> Any:
            yield _make_system_message(
                "init", {"tools": ["Read", "Write", "mcp__trading__get_positions"]}
            )
            yield make_result_message(result="done")

        with patch_sdk_client(mock_query):
            result = await _run(harness, "test prompt", AsyncMock())

        assert result.exited_clean

    async def test_no_mcp_tools_aborts(self) -> None:
        """Agent run should fail if init reports no MCP tools."""
        harness = ClaudeAgentSdkHarness()

        async def mock_query(prompt: str, options: Any) -> Any:
            yield _make_system_message("init", {"tools": ["Read", "Write", "Bash"]})
            yield make_result_message(result="done")

        with patch_sdk_client(mock_query):
            result = await _run(harness, "test prompt", AsyncMock())

        assert not result.exited_clean
        assert "MCP tools" in result.error

    async def test_result_is_error_fails_run(self) -> None:
        """ResultMessage with is_error=True should produce a failed AgentResult."""
        harness = ClaudeAgentSdkHarness()

        async def mock_query(prompt: str, options: Any) -> Any:
            yield make_result_message(
                result="partial output",
                is_error=True,
                num_turns=3,
            )

        with patch_sdk_client(mock_query):
            result = await _run(harness, "test prompt", AsyncMock())

        assert not result.exited_clean
        assert result.exit_code == 1
        assert "error" in result.error.lower()

    async def test_assistant_error_logged(self) -> None:
        """AssistantMessage with .error should be logged without aborting."""
        harness = ClaudeAgentSdkHarness()

        async def mock_query(prompt: str, options: Any) -> Any:
            yield _make_assistant_message_with_error("rate_limit")
            yield make_result_message(result="recovered")

        with patch_sdk_client(mock_query):
            result = await _run(harness, "test prompt", AsyncMock())

        # Stream ends naturally with ResultMessage — run succeeds
        assert result.exited_clean
        assert "recovered" in result.output
        # Error type should NOT be propagated when the run succeeds
        assert result.error_type == ""

    async def test_rate_limit_error_type_propagated(self) -> None:
        """rate_limit error type should be set on AgentResult when run fails."""
        harness = ClaudeAgentSdkHarness()

        async def mock_query(prompt: str, options: Any) -> Any:
            yield _make_assistant_message_with_error("rate_limit")
            yield make_result_message(result="", is_error=True, num_turns=1)

        with patch_sdk_client(mock_query):
            result = await _run(harness, "test prompt", AsyncMock())

        assert not result.exited_clean
        assert result.error_type == "rate_limit"
        assert result.is_rate_limited
        # Every exit path reports how many tools ran: a run rejected before any
        # is known to have done nothing, where None (unknown) is not.
        assert result.tool_uses == 0

    async def test_auth_refusal_error_type_propagated(self) -> None:
        """A credential the provider refuses (``oauth_org_not_allowed``, HTTP 403) is
        reported as ``auth`` so the credentials mark it refused — not as an unclassified
        failure they never hear about."""
        harness = ClaudeAgentSdkHarness()

        async def mock_query(prompt: str, options: Any) -> Any:
            yield _make_assistant_message_with_error("oauth_org_not_allowed")
            yield make_result_message(result="", is_error=True, num_turns=1)

        with patch_sdk_client(mock_query):
            result = await _run(harness, "test prompt", AsyncMock())

        assert not result.exited_clean
        assert result.error_type == "auth"
        assert result.is_auth_rejected and not result.is_rate_limited
        assert "oauth_org_not_allowed" in result.error
        assert result.tool_uses == 0

    async def test_auth_refusal_settles_the_credential(self) -> None:
        from printer.support.credentials import Credential, Credentials

        cred = Credential(token="sk-ant-a", label="a")
        harness = ClaudeAgentSdkHarness(credentials=Credentials(cred))

        async def mock_query(prompt: str, options: Any) -> Any:
            yield _make_assistant_message_with_error("oauth_org_not_allowed")
            yield make_result_message(result="", is_error=True, num_turns=1)

        with patch_sdk_client(mock_query):
            await _run(harness, "test prompt", AsyncMock())

        assert cred.is_refused
        assert cred.cooldown_until is None

    async def test_main_thread_server_error_is_a_provider_error(self) -> None:
        """The API failing after the CLI's own retries lifts when the provider
        recovers: reported as ``transient``, and the account stays in service."""
        from printer.support.credentials import Credential, Credentials

        cred = Credential(token="sk-ant-a", label="a")
        harness = ClaudeAgentSdkHarness(credentials=Credentials(cred))

        async def mock_query(prompt: str, options: Any) -> Any:
            yield _make_assistant_message_with_error("server_error")
            yield make_result_message(result="", is_error=True, num_turns=1)

        with patch_sdk_client(mock_query):
            result = await _run(harness, "test prompt", AsyncMock())

        assert result.is_transient
        assert cred.consecutive_caps == 0
        assert cred.cooldown_until is None and not cred.is_refused

    async def _stalled_run(self, *errors: Any) -> Any:
        """Yield *errors*, then go silent until the stall clock fires."""
        from printer.mcp.run_context import OutputCapture

        harness = ClaudeAgentSdkHarness()

        async def mock_query(prompt: str, options: Any) -> Any:
            for message in errors:
                yield message
            await asyncio.sleep(30)

        with (
            patch_sdk_client(mock_query),
            patch("printer.harnesses.claude_agent_sdk.STALL_TIMEOUT", 0.2),
        ):
            return await harness.run(
                "test prompt",
                SAMPLE_MCP,
                SAMPLE_SESSION_ID,
                output=AsyncMock(),
                output_model=CycleReport,
                output_capture=OutputCapture(),
                spawn=UNCONFINED,
            )

    async def test_subagent_server_error_does_not_classify_the_run(self) -> None:
        """A subagent's 5xx ends just that subagent; the parent's stall is its own."""
        result = await self._stalled_run(
            _make_assistant_message_with_error("server_error", parent_tool_use_id="tu-agent")
        )
        assert "stalled" in result.error
        assert result.error_type == ""

    async def test_subagent_cap_still_classifies_the_run(self) -> None:
        """A subagent shares the account, so its cap is the account's, and so is what
        the CLI said of the limit."""
        result = await self._stalled_run(
            make_rate_limit_event(**_WEEKLY_REJECTED),
            _make_assistant_message_with_error("rate_limit", parent_tool_use_id="tu-agent"),
        )
        assert result.is_rate_limited
        assert result.usage_limit == _WEEKLY_LIMIT

    async def test_cap_outranks_a_later_subagent_server_error(self) -> None:
        result = await self._stalled_run(
            _make_assistant_message_with_error("rate_limit"),
            _make_assistant_message_with_error("server_error", parent_tool_use_id="tu-agent"),
        )
        assert result.is_rate_limited

    async def test_rate_limit_bare_exception_caught(self) -> None:
        """Bare Exception from SDK after rate_limit events should set error_type."""
        harness = ClaudeAgentSdkHarness()

        async def mock_query(prompt: str, options: Any) -> Any:
            yield _make_assistant_message_with_error("rate_limit")
            yield make_result_message(result="", is_error=True, num_turns=1)
            raise Exception("Command failed with exit code 1")

        with patch_sdk_client(mock_query):
            result = await _run(harness, "test prompt", AsyncMock())

        assert not result.exited_clean
        assert result.error_type == "rate_limit"
        assert result.is_rate_limited
        assert "rate_limit" in result.error
        # A cap can arrive as a mid-stream abort: it must still report a tool count,
        # so a caller knows the run did nothing.
        assert result.tool_uses == 0

    async def test_bare_exception_without_stream_context_propagates(self) -> None:
        """Bare Exception without prior stream errors should propagate."""
        harness = ClaudeAgentSdkHarness()

        async def mock_query(prompt: str, options: Any) -> Any:
            yield _make_assistant_message("thinking...")
            raise Exception("unexpected bug in SDK")

        with (
            patch_sdk_client(mock_query),
            pytest.raises(Exception, match="unexpected bug in SDK"),
        ):
            await _run(harness, "test prompt", AsyncMock())

    async def test_stops_reading_once_the_run_is_over(self) -> None:
        """The CLI can report a finished ``end_turn`` run, then never close the
        stream; waiting on it until the cycle timeout throws completed work away
        as a failure."""
        harness = ClaudeAgentSdkHarness()

        async def mock_query(prompt: str, options: Any) -> Any:
            yield make_result_message(
                result="done",
                total_cost_usd=3.25183125,
                model_usage=_model_usage("claude-opus-5", 200, 500, 500, 300),
                stop_reason="end_turn",
            )
            await asyncio.sleep(30)  # stream never closes

        with patch_sdk_client(mock_query):
            result = await harness.run(
                "test prompt",
                SAMPLE_MCP,
                SAMPLE_SESSION_ID,
                output=AsyncMock(),
                timeout=5,
                spawn=UNCONFINED,
            )

        assert result.exited_clean
        assert result.metadata["cost_usd"] == "3.25183125"

    async def test_keeps_reading_while_submit_is_still_enforced(self) -> None:
        """A blocked Stop hook re-prompts inside the same stream, so a result
        that arrives before submit_output lands is not the end of the run."""
        from printer.mcp.run_context import OutputCapture

        harness = ClaudeAgentSdkHarness()
        capture = OutputCapture()
        report = CycleReport(summary="s", next_cycle_plan="n", wait_seconds=300)

        async def mock_query(prompt: str, options: Any) -> Any:
            yield make_result_message(result="premature")
            capture.value = report  # the re-prompt lands the submit
            yield make_result_message(result="done", total_cost_usd=1.5)

        with patch_sdk_client(mock_query):
            result = await harness.run(
                "test prompt",
                SAMPLE_MCP,
                SAMPLE_SESSION_ID,
                output=AsyncMock(),
                output_model=CycleReport,
                output_capture=capture,
                spawn=UNCONFINED,
            )

        assert result.exited_clean
        assert result.metadata["cost_usd"] == "1.5"

    async def test_error_result_ends_the_run_while_submit_is_still_enforced(self) -> None:
        """A turn-1 429 lands before anything is submitted. No Stop fires after
        an error result, so nothing re-prompts: a loop that kept waiting would burn
        a watcher check's full 300s budget on a rejection known in under two
        seconds, and its cancellation would skip the credential cooldown, so the
        retry would meet the cap again at once."""
        from printer.mcp.run_context import OutputCapture

        harness = ClaudeAgentSdkHarness()

        async def mock_query(prompt: str, options: Any) -> Any:
            yield _make_assistant_message_with_error("rate_limit")
            yield make_result_message(result="", is_error=True, num_turns=1)
            await asyncio.sleep(30)  # the CLI keeps the session open

        with patch_sdk_client(mock_query):
            result = await harness.run(
                "test prompt",
                SAMPLE_MCP,
                SAMPLE_SESSION_ID,
                output=AsyncMock(),
                output_model=CycleReport,
                output_capture=OutputCapture(),
                timeout=5,
                spawn=UNCONFINED,
            )

        assert not result.exited_clean
        assert result.is_rate_limited
        assert result.tool_uses == 0

    async def test_cuts_the_run_when_the_agent_keeps_working_after_submit(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Regression: the agent submitted, said "Cycle complete",
        then ran another 9 tool calls until the cycle timeout threw the finished
        work away. Once the report is in, the run ends on its own clock."""
        import printer.harnesses.claude_agent_sdk as sdk_mod
        from printer.mcp.run_context import OutputCapture

        monkeypatch.setattr(sdk_mod, "POST_SUBMIT_GRACE", 0.05)
        harness = ClaudeAgentSdkHarness()
        capture = OutputCapture()
        report = CycleReport(summary="submitted", next_cycle_plan="n", wait_seconds=300)
        turns = 0

        async def mock_query(prompt: str, options: Any) -> Any:
            nonlocal turns
            capture.value = report
            while True:  # the agent never yields a terminal result
                turns += 1
                await asyncio.sleep(0.01)
                yield _make_assistant_message(f"still working {turns}")

        with patch_sdk_client(mock_query):
            result = await asyncio.wait_for(
                harness.run(
                    "test prompt",
                    SAMPLE_MCP,
                    SAMPLE_SESSION_ID,
                    output=AsyncMock(),
                    output_model=CycleReport,
                    output_capture=capture,
                    timeout=30,
                    spawn=UNCONFINED,
                ),
                timeout=10,
            )

        assert result.exited_clean
        assert result.structured_output is report
        assert "timed out" not in result.error
        assert turns < 500  # cut early, not run to the turn ceiling

    async def _run_until_post_submit_cut(
        self,
        monkeypatch: pytest.MonkeyPatch,
        *,
        after_interrupt: Callable[[], Any] | None = None,
        output: Any | None = None,
    ) -> tuple[Any, CycleReport]:
        """Submit, then go silent until the wrap-up clock cuts the run."""
        import printer.harnesses.claude_agent_sdk as sdk_mod
        from printer.mcp.run_context import OutputCapture

        monkeypatch.setattr(sdk_mod, "POST_SUBMIT_GRACE", 0.05)
        monkeypatch.setattr(sdk_mod, "_INTERRUPT_DRAIN_SECONDS", 0.05)
        capture = OutputCapture()
        report = CycleReport(summary="submitted", next_cycle_plan="n", wait_seconds=300)

        async def mock_query(prompt: str, options: Any) -> Any:
            capture.value = report
            yield _make_assistant_message("Cycle complete.")
            await asyncio.sleep(3600)  # never speaks again

        with patch_sdk_client(mock_query, after_interrupt=after_interrupt):
            result = await asyncio.wait_for(
                ClaudeAgentSdkHarness().run(
                    "test prompt",
                    SAMPLE_MCP,
                    SAMPLE_SESSION_ID,
                    output=output if output is not None else AsyncMock(),
                    output_model=CycleReport,
                    output_capture=capture,
                    timeout=30,
                    spawn=UNCONFINED,
                ),
                timeout=10,
            )
        return result, report

    async def test_cuts_the_run_when_the_agent_goes_silent_after_submit(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The other half of that regression: 8.6 minutes of no events at all after
        the report landed. That is the wrap-up clock expiring, not a stall, so
        the run finishes on its own output instead of being recorded failed."""
        result, report = await self._run_until_post_submit_cut(monkeypatch)
        assert result.exited_clean
        assert result.structured_output is report
        assert "stalled" not in result.error

    async def test_post_submit_cut_leaves_a_transcript_marker(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Regression: a cut mid-thought left a transcript that simply
        stops, so neither the next wake nor the review agents could tell the
        agent was still working. The cut now writes itself into the event log."""
        from printer.harnesses.claude_common import POST_SUBMIT_CUT_NOTE
        from printer.tracking.models import ErrorEvent

        output = AsyncMock()
        await self._run_until_post_submit_cut(monkeypatch, output=output)
        emitted = [c.args[0] for c in output.emit.await_args_list]
        assert any(isinstance(e, ErrorEvent) and e.content == POST_SUBMIT_CUT_NOTE for e in emitted)

    async def test_post_submit_cut_salvages_usage_by_interrupting(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Regression: every cut row recorded NULL cost because the
        abandoned stream never delivered the ResultMessage. Interrupting the CLI
        makes it report its aborted turn — cost and tokens included."""

        async def aborted_turn() -> Any:
            yield _make_assistant_message("stopping")
            yield make_result_message(
                result="",
                total_cost_usd=4.25,
                model_usage=_model_usage("claude-opus-5", 1000, 50),
            )

        result, report = await self._run_until_post_submit_cut(
            monkeypatch, after_interrupt=aborted_turn
        )
        assert result.exited_clean
        assert result.structured_output is report
        assert result.metadata["cost_usd"] == "4.25"
        assert result.metadata["input_tokens"] == "1000"

    async def test_wedged_cli_bounds_the_drain(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A CLI that never answers the interrupt costs the drain bound, not the cycle."""

        async def never_answers() -> Any:
            await asyncio.sleep(3600)
            yield make_result_message()

        result, report = await self._run_until_post_submit_cut(
            monkeypatch, after_interrupt=never_answers
        )
        assert result.exited_clean
        assert result.structured_output is report
        assert "cost_usd" not in result.metadata

    async def test_stall_cut_salvages_usage_by_interrupting(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import printer.harnesses.claude_agent_sdk as sdk_mod
        from printer.mcp.run_context import OutputCapture

        monkeypatch.setattr(sdk_mod, "STALL_TIMEOUT", 0.1)
        harness = ClaudeAgentSdkHarness()

        async def mock_query(prompt: str, options: Any) -> Any:
            yield _make_assistant_message("thinking...")
            await asyncio.sleep(3600)

        async def aborted_turn() -> Any:
            yield make_result_message(result="", total_cost_usd=1.75)

        with patch_sdk_client(mock_query, after_interrupt=aborted_turn):
            result = await harness.run(
                "test prompt",
                SAMPLE_MCP,
                SAMPLE_SESSION_ID,
                output=AsyncMock(),
                output_model=CycleReport,
                output_capture=OutputCapture(),
                spawn=UNCONFINED,
            )

        assert not result.exited_clean
        assert "stalled" in result.error
        assert result.metadata["cost_usd"] == "1.75"

    async def test_harness_tasks_tracked_on_the_capture_slot(self) -> None:
        """Native background work is visible to submit_output's in-flight nudge
        from TaskStarted until either terminal message clears it."""
        from claude_agent_sdk.types import (
            TaskNotificationMessage,
            TaskStartedMessage,
            TaskUpdatedMessage,
        )

        from printer.mcp.run_context import OutputCapture

        harness = ClaudeAgentSdkHarness()
        capture = OutputCapture()
        seen: list[dict[str, tuple[str, str]]] = []

        def started(task_id: str, task_type: str) -> Any:
            return TaskStartedMessage(
                subtype="task_started",
                data={},
                task_id=task_id,
                description=f"work {task_id}",
                uuid=f"u-{task_id}",
                session_id="sess-1",
                tool_use_id=f"tu-{task_id}",
                task_type=task_type,
            )

        async def mock_query(prompt: str, options: Any) -> Any:
            yield started("agent-1", "local_agent")
            yield started("bash-1", "local_bash")
            seen.append({k: (v.task_type, v.description) for k, v in capture.harness_tasks.items()})
            yield TaskUpdatedMessage(
                subtype="task_updated",
                data={},
                task_id="bash-1",
                patch={"status": "killed"},
                status="killed",
            )
            yield TaskUpdatedMessage(
                subtype="task_updated",
                data={},
                task_id="agent-1",
                patch={"status": "running"},
                status="running",
            )
            seen.append({k: (v.task_type, v.description) for k, v in capture.harness_tasks.items()})
            yield TaskNotificationMessage(
                subtype="task_notification",
                data={},
                task_id="agent-1",
                status="completed",
                output_file="/nonexistent",
                summary="done",
                uuid="u-n",
                session_id="sess-1",
                tool_use_id="tu-agent-1",
            )
            seen.append({k: (v.task_type, v.description) for k, v in capture.harness_tasks.items()})
            capture.value = CycleReport(summary="s", next_cycle_plan="n", wait_seconds=300)
            yield make_result_message(result="done")

        with patch_sdk_client(mock_query):
            result = await harness.run(
                "test prompt",
                SAMPLE_MCP,
                SAMPLE_SESSION_ID,
                output=AsyncMock(),
                output_model=CycleReport,
                output_capture=capture,
                spawn=UNCONFINED,
            )

        assert result.exited_clean
        assert seen == [
            {"agent-1": ("local_agent", "work agent-1"), "bash-1": ("local_bash", "work bash-1")},
            {"agent-1": ("local_agent", "work agent-1")},
            {},
        ]

    async def test_grace_does_not_pre_empt_a_normal_finish(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The happy path must still exit through the terminal result, which is
        what carries cost/token metadata — the cut is a backstop, not the norm."""
        import printer.harnesses.claude_agent_sdk as sdk_mod
        from printer.mcp.run_context import OutputCapture

        monkeypatch.setattr(sdk_mod, "POST_SUBMIT_GRACE", 0.05)
        harness = ClaudeAgentSdkHarness()
        capture = OutputCapture()
        report = CycleReport(summary="s", next_cycle_plan="n", wait_seconds=300)

        async def mock_query(prompt: str, options: Any) -> Any:
            capture.value = report
            yield make_result_message(result="done", total_cost_usd=2.5)

        with patch_sdk_client(mock_query):
            result = await harness.run(
                "test prompt",
                SAMPLE_MCP,
                SAMPLE_SESSION_ID,
                output=AsyncMock(),
                output_model=CycleReport,
                output_capture=capture,
                spawn=UNCONFINED,
            )

        assert result.exited_clean
        assert result.metadata["cost_usd"] == "2.5"

    async def test_no_cut_before_the_report_lands(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """An agent that hasn't submitted yet is still doing the cycle's work —
        only STALL_TIMEOUT governs it, never the wrap-up clock."""
        import printer.harnesses.claude_agent_sdk as sdk_mod
        from printer.mcp.run_context import OutputCapture

        monkeypatch.setattr(sdk_mod, "POST_SUBMIT_GRACE", 0.05)
        harness = ClaudeAgentSdkHarness()
        capture = OutputCapture()
        report = CycleReport(summary="s", next_cycle_plan="n", wait_seconds=300)

        async def mock_query(prompt: str, options: Any) -> Any:
            for i in range(6):  # well past the grace, still pre-submit
                await asyncio.sleep(0.02)
                yield _make_assistant_message(f"working {i}")
            capture.value = report
            yield make_result_message(result="done")

        with patch_sdk_client(mock_query):
            result = await harness.run(
                "test prompt",
                SAMPLE_MCP,
                SAMPLE_SESSION_ID,
                output=AsyncMock(),
                output_model=CycleReport,
                output_capture=capture,
                spawn=UNCONFINED,
            )

        assert result.exited_clean
        assert result.structured_output is report

    async def test_reprompts_unsubmitted_results_until_the_budget_is_spent(self) -> None:
        """Each result without a report earns one re-prompt, up to
        MAX_OUTPUT_CONTINUATIONS; then the run ends without waiting on the stream."""
        from printer.harnesses.base import MAX_OUTPUT_CONTINUATIONS, continuation_prompt
        from printer.mcp.run_context import OutputCapture

        harness = ClaudeAgentSdkHarness()
        queries: list[str] = []

        async def mock_query(prompt: str, options: Any) -> Any:
            for _ in range(MAX_OUTPUT_CONTINUATIONS + 1):
                yield make_result_message(result="not yet", total_cost_usd=2.0)
            await asyncio.sleep(30)  # stream never closes

        with patch_sdk_client(mock_query, on_query=queries.append):
            result = await harness.run(
                "test prompt",
                SAMPLE_MCP,
                SAMPLE_SESSION_ID,
                output=AsyncMock(),
                output_model=CycleReport,
                output_capture=OutputCapture(),
                timeout=5,
                spawn=UNCONFINED,
            )

        assert queries == ["test prompt", *[continuation_prompt()] * MAX_OUTPUT_CONTINUATIONS]
        assert result.error_type == "missing_output"
        assert result.metadata["cost_usd"] == "2.0"

    async def test_api_error_return_reports_what_the_run_spent(self) -> None:
        """These returns had the numbers in scope and dropped them — 1101 runs
        in 90 days of prod recorded NULL cost this way."""
        from printer.mcp.run_context import OutputCapture

        harness = ClaudeAgentSdkHarness()

        async def mock_query(prompt: str, options: Any) -> Any:
            yield make_result_message(result="", total_cost_usd=3.25)
            yield _make_assistant_message_with_error("rate_limit")
            raise RuntimeError("Claude Code returned an error result")

        with patch_sdk_client(mock_query):
            result = await harness.run(
                "test prompt",
                SAMPLE_MCP,
                SAMPLE_SESSION_ID,
                output=AsyncMock(),
                output_model=CycleReport,
                output_capture=OutputCapture(),
                spawn=UNCONFINED,
            )

        assert not result.exited_clean
        assert result.metadata["cost_usd"] == "3.25"
        # The peak-context alert sizes its window off ``model``.
        assert result.metadata["model"] == harness.model

    async def test_stall_return_reports_what_the_run_spent(self) -> None:
        """The other error return that dropped in-scope numbers. Reachable only
        while submit is still enforced, which is what keeps the loop reading."""
        from printer.mcp.run_context import OutputCapture

        harness = ClaudeAgentSdkHarness()

        async def mock_query(prompt: str, options: Any) -> Any:
            yield make_result_message(result="", total_cost_usd=7.5)
            await asyncio.sleep(30)  # no further events → stall

        with (
            patch_sdk_client(mock_query),
            patch("printer.harnesses.claude_agent_sdk.STALL_TIMEOUT", 0.2),
        ):
            result = await harness.run(
                "test prompt",
                SAMPLE_MCP,
                SAMPLE_SESSION_ID,
                output=AsyncMock(),
                output_model=CycleReport,
                output_capture=OutputCapture(),
                spawn=UNCONFINED,
            )

        assert not result.exited_clean
        assert "stalled" in result.error
        assert result.metadata["cost_usd"] == "7.5"

    async def test_peak_context_survives_a_run_with_no_result_message(self) -> None:
        """``peak_context_tokens`` is observed per assistant turn, so it exists
        even when the stream ends without the CLI's terminal result."""
        harness = ClaudeAgentSdkHarness()

        async def mock_query(prompt: str, options: Any) -> Any:
            yield _make_assistant_message(
                "turn",
                usage={
                    "input_tokens": 200,
                    "cache_creation_input_tokens": 1500,
                    "cache_read_input_tokens": 8000,
                    "output_tokens": 100,
                },
            )

        with patch_sdk_client(mock_query):
            result = await _run(harness, "test prompt", AsyncMock())

        assert result.metadata["peak_context_tokens"] == "9700"

    async def test_result_metadata_populated(self) -> None:
        """ResultMessage metrics should appear in AgentResult.metadata."""
        harness = ClaudeAgentSdkHarness()

        async def mock_query(prompt: str, options: Any) -> Any:
            yield make_result_message(
                result="done",
                total_cost_usd=0.42,
                model_usage=_model_usage("claude-opus-5", 200, 500, 500, 300),
                duration_ms=5000,
                num_turns=8,
            )

        with patch_sdk_client(mock_query):
            result = await _run(harness, "test prompt", AsyncMock())

        assert result.exited_clean
        assert result.metadata["cost_usd"] == "0.42"
        # input_tokens should be the total: 200 + 300 + 500 = 1000
        assert result.metadata["input_tokens"] == "1000"
        assert result.metadata["output_tokens"] == "500"
        assert result.metadata["cache_read_input_tokens"] == "500"
        assert result.metadata["cache_creation_input_tokens"] == "300"

    async def test_peak_context_tracked_in_metadata(self) -> None:
        """Peak context tokens across AssistantMessages should appear in metadata."""
        harness = ClaudeAgentSdkHarness()

        async def mock_query(prompt: str, options: Any) -> Any:
            # Turn 1: 100 + 3000 + 5000 = 8100 context tokens
            yield _make_assistant_message(
                "turn 1",
                usage={
                    "input_tokens": 100,
                    "cache_creation_input_tokens": 3000,
                    "cache_read_input_tokens": 5000,
                    "output_tokens": 200,
                },
            )
            # Turn 2: 200 + 500 + 9000 = 9700 context tokens (peak)
            yield _make_assistant_message(
                "turn 2",
                usage={
                    "input_tokens": 200,
                    "cache_creation_input_tokens": 500,
                    "cache_read_input_tokens": 9000,
                    "output_tokens": 300,
                },
            )
            # Turn 3: 50 + 0 + 8000 = 8050 (lower than peak)
            yield _make_assistant_message(
                "turn 3",
                usage={
                    "input_tokens": 50,
                    "cache_creation_input_tokens": 0,
                    "cache_read_input_tokens": 8000,
                    "output_tokens": 100,
                },
            )
            yield make_result_message(result="done")

        with patch_sdk_client(mock_query):
            result = await _run(harness, "test prompt", AsyncMock())

        assert result.exited_clean
        assert result.metadata["peak_context_tokens"] == "9700"

    async def test_peak_context_in_run_summary(self) -> None:
        """Peak context should appear in the run summary output."""
        harness = ClaudeAgentSdkHarness()
        capture, received = make_output_capture()

        async def mock_query(prompt: str, options: Any) -> Any:
            yield _make_assistant_message(
                "thinking",
                usage={
                    "input_tokens": 500,
                    "cache_creation_input_tokens": 4000,
                    "cache_read_input_tokens": 50000,
                    "output_tokens": 200,
                },
            )
            yield make_result_message(
                result="done",
                usage={"input_tokens": 500, "output_tokens": 200},
                duration_ms=5000,
            )

        with patch_sdk_client(mock_query):
            await _run(harness, "test prompt", capture)

        combined = "".join(received)
        # 500 + 4000 + 50000 = 54500 → "54k"
        assert "peak context: 54k" in combined

    async def test_result_metadata_without_cost(self) -> None:
        """Metadata should omit cost_usd when total_cost_usd is None."""
        harness = ClaudeAgentSdkHarness()

        async def mock_query(prompt: str, options: Any) -> Any:
            yield make_result_message(result="done")

        with patch_sdk_client(mock_query):
            result = await _run(harness, "test prompt", AsyncMock())

        assert result.exited_clean
        assert "cost_usd" not in result.metadata

    async def test_complete_captures_cost_and_usage(self) -> None:
        """complete() returns the text plus cost/token metadata from the ResultMessage."""
        harness = ClaudeAgentSdkHarness()

        async def mock_query(prompt: str, options: Any) -> Any:
            yield make_result_message(
                result="a summary",
                total_cost_usd=0.0123,
                model_usage=_model_usage("claude-opus-5", 5, 40, 1000, 200),
            )

        with patch("claude_agent_sdk.query", side_effect=mock_query):
            result = await harness.complete("summarize this", spawn=UNCONFINED)

        assert result.text == "a summary"
        assert result.metadata["cost_usd"] == "0.0123"
        assert result.metadata["output_tokens"] == "40"
        # input_tokens is the cache-inclusive total (5 + 200 + 1000).
        assert result.metadata["input_tokens"] == "1205"
        assert result.metadata["cache_read_input_tokens"] == "1000"

    async def test_stderr_callback_passed(self) -> None:
        """Verify stderr callback is set on ClaudeAgentOptions."""
        harness = ClaudeAgentSdkHarness()
        captured_options: list[Any] = []

        async def mock_query(prompt: str, options: Any) -> Any:
            captured_options.append(options)
            yield make_result_message()

        with patch_sdk_client(mock_query):
            await _run(harness, "test prompt", AsyncMock())

        assert len(captured_options) == 1
        assert captured_options[0].stderr is not None

    async def test_default_effort_xhigh(self) -> None:
        """Default effort='xhigh' should be forwarded to ClaudeAgentOptions."""
        harness = ClaudeAgentSdkHarness()
        assert harness.effort == "xhigh"
        captured_options: list[Any] = []

        async def mock_query(prompt: str, options: Any) -> Any:
            captured_options.append(options)
            yield make_result_message()

        with patch_sdk_client(mock_query):
            await _run(harness, "test prompt", AsyncMock())

        assert len(captured_options) == 1
        assert captured_options[0].effort == "xhigh"

    async def test_custom_effort_forwarded(self) -> None:
        """Custom effort value should be passed through to ClaudeAgentOptions."""
        harness = ClaudeAgentSdkHarness(effort="medium")
        captured_options: list[Any] = []

        async def mock_query(prompt: str, options: Any) -> Any:
            captured_options.append(options)
            yield make_result_message()

        with patch_sdk_client(mock_query):
            await _run(harness, "test prompt", AsyncMock())

        assert len(captured_options) == 1
        assert captured_options[0].effort == "medium"

    async def test_unrestricted_false_disallows_bash_write_edit(self) -> None:
        """Normal mode blocks Bash/Write/Edit/NotebookEdit plus always-disallowed."""
        harness = ClaudeAgentSdkHarness()
        captured_options: list[Any] = []

        async def mock_query(prompt: str, options: Any) -> Any:
            captured_options.append(options)
            yield make_result_message()

        with patch_sdk_client(mock_query):
            await harness.run(
                "test prompt",
                SAMPLE_MCP,
                SAMPLE_SESSION_ID,
                output=AsyncMock(),
                tool_access=ToolAccess.RESTRICTED,
                spawn=UNCONFINED,
            )

        disallowed = captured_options[0].disallowed_tools
        for tool in _ALWAYS_DISALLOWED:
            assert tool in disallowed
        for tool in RESTRICTED_DISALLOWED:
            assert tool in disallowed

    async def test_unrestricted_true_allows_bash_write_edit(self) -> None:
        """Unrestricted mode should only block always-disallowed tools, not Bash/Write/Edit."""
        harness = ClaudeAgentSdkHarness()
        captured_options: list[Any] = []

        async def mock_query(prompt: str, options: Any) -> Any:
            captured_options.append(options)
            yield make_result_message()

        with patch_sdk_client(mock_query):
            await harness.run(
                "test prompt",
                SAMPLE_MCP,
                SAMPLE_SESSION_ID,
                output=AsyncMock(),
                tool_access=ToolAccess.UNRESTRICTED,
                spawn=UNCONFINED,
            )

        disallowed = captured_options[0].disallowed_tools
        for tool in _ALWAYS_DISALLOWED:
            assert tool in disallowed
        for tool in RESTRICTED_DISALLOWED:
            assert tool not in disallowed

    async def test_read_only_blocks_write_edit_allows_read(self) -> None:
        """READ_ONLY's deny list blocks Write/Edit and none of Bash, Read, Grep, Glob."""
        harness = ClaudeAgentSdkHarness()
        captured_options: list[Any] = []

        async def mock_query(prompt: str, options: Any) -> Any:
            captured_options.append(options)
            yield make_result_message()

        with patch_sdk_client(mock_query):
            await harness.run(
                "test prompt",
                SAMPLE_MCP,
                SAMPLE_SESSION_ID,
                output=AsyncMock(),
                tool_access=ToolAccess.READ_ONLY,
                spawn=UNCONFINED,
            )

        disallowed = captured_options[0].disallowed_tools
        for tool in _ALWAYS_DISALLOWED:
            assert tool in disallowed
        assert "Write" in disallowed
        assert "Edit" in disallowed
        assert "Bash" not in disallowed
        assert "Read" not in disallowed
        assert "Grep" not in disallowed
        assert "Glob" not in disallowed

    @pytest.mark.parametrize(
        ("tool_access", "mode_tools"),
        [
            (ToolAccess.RESTRICTED, {"Glob", "Grep"}),
            (ToolAccess.READ_ONLY, {"Bash", "Monitor"}),
            (ToolAccess.UNRESTRICTED, {"Bash", "Monitor", "Write", "Edit"}),
        ],
    )
    @pytest.mark.parametrize("native_web_search", [True, False])
    async def test_builtin_tools_are_an_explicit_allowlist(
        self, tool_access: ToolAccess, mode_tools: set[str], native_web_search: bool
    ) -> None:
        """Each mode names the built-ins it gets, so one a CLI release adds
        reaches no agent unasked. Glob and Grep go only where Bash doesn't,
        Monitor only where it does."""
        harness = ClaudeAgentSdkHarness(native_web_search=native_web_search)
        captured_options: list[Any] = []

        async def mock_query(prompt: str, options: Any) -> Any:
            captured_options.append(options)
            yield make_result_message()

        with patch_sdk_client(mock_query):
            await harness.run(
                "test prompt",
                SAMPLE_MCP,
                SAMPLE_SESSION_ID,
                output=AsyncMock(),
                tool_access=tool_access,
                spawn=UNCONFINED,
            )

        options = captured_options[0]
        expected = {
            "Agent",
            "Read",
            "ReadMcpResourceDirTool",
            "SendMessage",
            "TaskStop",
            "WaitForMcpServers",
        }
        expected |= mode_tools | ({"WebSearch"} if native_web_search else set())
        assert sorted(options.tools) == sorted(expected)
        assert not expected & set(options.disallowed_tools)

    async def test_permission_mode_bypass_and_max_turns(self) -> None:
        """Options must set bypassPermissions and max_turns=500 for headless agent."""
        harness = ClaudeAgentSdkHarness()
        captured_options: list[Any] = []

        async def mock_query(prompt: str, options: Any) -> Any:
            captured_options.append(options)
            yield make_result_message()

        with patch_sdk_client(mock_query):
            await _run(harness, "test prompt", AsyncMock())

        opts = captured_options[0]
        assert opts.permission_mode == "bypassPermissions"
        assert opts.max_turns == _MAX_TURNS

    async def test_content_block_stop_flushes_tool_input(self) -> None:
        """Tool input accumulated via input_json_delta should flush on content_block_stop."""
        harness = ClaudeAgentSdkHarness()
        capture, received = make_output_capture()

        async def mock_query(prompt: str, options: Any) -> Any:
            yield _make_stream_event(
                {
                    "type": "content_block_start",
                    "content_block": {"type": "tool_use", "name": "get_quote", "id": "tu-1"},
                }
            )
            yield _make_stream_event(
                {
                    "type": "content_block_delta",
                    "delta": {"type": "input_json_delta", "partial_json": '{"sym'},
                }
            )
            yield _make_stream_event(
                {
                    "type": "content_block_delta",
                    "delta": {"type": "input_json_delta", "partial_json": 'bol":"AAPL"}'},
                }
            )
            yield _make_stream_event({"type": "content_block_stop"})
            yield make_result_message()

        with patch_sdk_client(mock_query):
            await _run(harness, "test prompt", capture)

        combined = "".join(received)
        assert '{"symbol":"AAPL"}' in combined

    async def test_tool_names_mapped_to_tool_results(self) -> None:
        """Stream tool_names[id] should map tool_use_id in UserMessage to correct tool name."""
        harness = ClaudeAgentSdkHarness()
        capture, received = make_output_capture()

        async def mock_query(prompt: str, options: Any) -> Any:
            # Stream event registers tool name for id "tu-42"
            yield _make_stream_event(
                {
                    "type": "content_block_start",
                    "content_block": {"type": "tool_use", "name": "get_quote", "id": "tu-42"},
                }
            )
            yield _make_stream_event({"type": "content_block_stop"})
            # UserMessage references same tool_use_id
            yield _make_user_message_with_tool_result("tu-42", "price: 150.00")
            yield make_result_message()

        with patch_sdk_client(mock_query):
            await _run(harness, "test prompt", capture)

        combined = "".join(received)
        # Block signals include tool name
        assert "get_quote" in combined
        assert "price: 150.00" in combined

    async def test_system_prompt_passed_as_plain_string(self) -> None:
        """System prompt should be passed as a plain string, not a preset."""
        harness = ClaudeAgentSdkHarness()
        captured_options: list[Any] = []

        async def mock_query(prompt: str, options: Any) -> Any:
            captured_options.append(options)
            yield make_result_message()

        with patch_sdk_client(mock_query):
            await harness.run(
                "test prompt",
                SAMPLE_MCP,
                SAMPLE_SESSION_ID,
                output=AsyncMock(),
                system_prompt="You are a trading agent.",
                spawn=UNCONFINED,
            )

        sys_prompt = captured_options[0].system_prompt
        assert sys_prompt == "You are a trading agent."

    async def test_no_system_prompt_yields_none(self) -> None:
        """Empty system_prompt should not set a SystemPromptPreset."""
        harness = ClaudeAgentSdkHarness()
        captured_options: list[Any] = []

        async def mock_query(prompt: str, options: Any) -> Any:
            captured_options.append(options)
            yield make_result_message()

        with patch_sdk_client(mock_query):
            await harness.run(
                "test prompt",
                SAMPLE_MCP,
                SAMPLE_SESSION_ID,
                output=AsyncMock(),
                system_prompt="",
                spawn=UNCONFINED,
            )

        assert captured_options[0].system_prompt is None

    async def test_thinking_block_flow(self) -> None:
        """Thinking start → thinking_delta → stop should emit thinking tag and content."""
        harness = ClaudeAgentSdkHarness()
        capture, received = make_output_capture()

        async def mock_query(prompt: str, options: Any) -> Any:
            yield _make_stream_event(
                {
                    "type": "content_block_start",
                    "content_block": {"type": "thinking"},
                }
            )
            yield _make_stream_event(
                {
                    "type": "content_block_delta",
                    "delta": {"type": "thinking_delta", "thinking": "let me consider "},
                }
            )
            yield _make_stream_event(
                {
                    "type": "content_block_delta",
                    "delta": {"type": "thinking_delta", "thinking": "the market outlook"},
                }
            )
            yield _make_stream_event({"type": "content_block_stop"})
            yield make_result_message()

        with patch_sdk_client(mock_query):
            await _run(harness, "test prompt", capture)

        combined = "".join(received)
        assert "[block:thinking]" in combined
        assert "let me consider " in combined
        assert "the market outlook" in combined

    async def test_cancelled_error_propagates(self) -> None:
        """CancelledError should propagate (not be swallowed)."""
        harness = ClaudeAgentSdkHarness()

        async def mock_query(prompt: str, options: Any) -> Any:
            raise asyncio.CancelledError()
            yield  # make it a generator

        with (
            patch_sdk_client(mock_query),
            pytest.raises(asyncio.CancelledError),
        ):
            await _run(harness, "test prompt", AsyncMock())

    async def test_task_notification_failed_surfaces_in_output(self) -> None:
        """A failed background subagent surfaces its summary as a TOOL_ERROR block
        attributed to the launching Agent tool_use_id."""
        harness = ClaudeAgentSdkHarness()
        sink = AsyncMock()

        async def mock_query(prompt: str, options: Any) -> Any:
            from claude_agent_sdk.types import TaskNotificationMessage

            yield TaskNotificationMessage(
                subtype="task_notification",
                data={},
                task_id="task-1",
                status="failed",
                output_file="/tmp/out",
                summary="sub-agent failed to complete",
                uuid="uuid-1",
                session_id="sess-1",
                tool_use_id="tu-agent",
            )
            yield make_result_message(result="done")

        with patch_sdk_client(mock_query):
            result = await _run(harness, "test prompt", sink)

        assert result.exited_clean
        sub_events = _events_with_parent(sink, "tu-agent")
        assert len(sub_events) == 1
        assert isinstance(sub_events[0], ErrorEvent)
        assert "(failed)" in sub_events[0].content
        assert "sub-agent failed to complete" in sub_events[0].content

    @pytest.mark.parametrize(
        ("task_type", "status", "level"),
        [
            ("local_agent", "failed", "warning"),
            ("local_bash", "failed", "info"),
            ("local_agent", "stopped", "info"),
            (None, "failed", "warning"),
        ],
    )
    async def test_task_notification_log_level_by_kind(
        self, task_type: str | None, status: str, level: str
    ) -> None:
        """Only a failed subagent (or a task of unknown kind) logs as a warning —
        a background shell exiting non-zero or a stopped task is agent-level."""
        from claude_agent_sdk.types import TaskUpdatedMessage

        harness = ClaudeAgentSdkHarness()

        async def mock_query(prompt: str, options: Any) -> Any:
            if task_type is not None:
                yield _make_task_started("task-1", task_type)
            # A terminal update can drop the in-flight entry before the notification.
            yield TaskUpdatedMessage(
                subtype="task_updated", data={}, task_id="task-1", patch={}, status=status
            )
            yield _make_task_notification("task-1", status=status, summary="ended")
            yield make_result_message(result="done")

        with structlog.testing.capture_logs() as captured, patch_sdk_client(mock_query):
            await _run(harness, "test prompt", AsyncMock())

        [line] = [e for e in captured if e["event"] == "task_notification"]
        assert line["log_level"] == level
        assert line["task_type"] == task_type

    async def test_task_notification_completed_writes_summary(self) -> None:
        """A completed background subagent surfaces its summary as a TEXT block
        attributed to the launching Agent tool_use_id."""
        harness = ClaudeAgentSdkHarness()
        sink = AsyncMock()

        async def mock_query(prompt: str, options: Any) -> Any:
            from claude_agent_sdk.types import TaskNotificationMessage

            yield TaskNotificationMessage(
                subtype="task_notification",
                data={},
                task_id="task-1",
                status="completed",
                output_file="/tmp/out",
                summary="NVDA consensus: strong Q1 with $43B revenue guide.",
                uuid="uuid-1",
                session_id="sess-1",
                tool_use_id="tu-agent",
            )
            yield make_result_message(result="done")

        with patch_sdk_client(mock_query):
            result = await _run(harness, "test prompt", sink)

        assert result.exited_clean
        sub_events = _events_with_parent(sink, "tu-agent")
        assert len(sub_events) == 1
        assert sub_events[0].event_type == EventType.TEXT
        assert "NVDA consensus: strong Q1 with $43B revenue guide." in sub_events[0].content
        assert "(completed)" not in sub_events[0].content  # status prefix only on failure

    @pytest.mark.parametrize("task_type", ["local_agent", "local_bash", None])
    async def test_task_notification_completed_surfaces_the_summary(
        self, tmp_path: Path, task_type: str | None
    ) -> None:
        """A completed task's report is the notice's summary, the text the CLI hands
        the agent, a background subagent's included: a transcript at output_file
        that still holds an interim reply is not read."""
        harness = ClaudeAgentSdkHarness()
        sink = AsyncMock()

        output_file = tmp_path / "task.output"
        interim = {"role": "assistant", "content": [{"type": "text", "text": "INTERIM waiting"}]}
        output_file.write_text(json.dumps({"message": interim}))
        report = "Verdict: WEAK — post-rally entry."

        async def mock_query(prompt: str, options: Any) -> Any:
            if task_type is not None:
                yield _make_task_started("task-1", task_type)
            yield _make_task_notification("task-1", summary=report, output_file=str(output_file))
            yield make_result_message(result="done")

        with patch_sdk_client(mock_query):
            result = await _run(harness, "test prompt", sink)

        assert result.exited_clean
        [event] = _events_with_parent(sink, "tu-task-1")
        assert event.event_type == EventType.TEXT
        assert event.content == report

    async def test_task_notification_empty_summary_emits_nothing(self) -> None:
        """Don't emit a block when the SDK gives us an empty summary."""
        harness = ClaudeAgentSdkHarness()
        sink = AsyncMock()

        async def mock_query(prompt: str, options: Any) -> Any:
            from claude_agent_sdk.types import TaskNotificationMessage

            yield TaskNotificationMessage(
                subtype="task_notification",
                data={},
                task_id="task-1",
                status="completed",
                output_file="/tmp/out",
                summary="",
                uuid="uuid-1",
                session_id="sess-1",
                tool_use_id="tu-agent",
            )
            yield make_result_message(result="done")

        with patch_sdk_client(mock_query):
            await _run(harness, "test prompt", sink)

        assert _events_with_parent(sink, "tu-agent") == []

    async def test_task_started_does_not_abort(self) -> None:
        """TaskStartedMessage should be logged without aborting the run."""
        harness = ClaudeAgentSdkHarness()

        async def mock_query(prompt: str, options: Any) -> Any:
            from claude_agent_sdk.types import TaskStartedMessage

            yield TaskStartedMessage(
                subtype="task_started",
                data={},
                task_id="task-1",
                description="Researching market conditions",
                uuid="uuid-1",
                session_id="sess-1",
            )
            yield make_result_message(result="done")

        with patch_sdk_client(mock_query):
            result = await _run(harness, "test prompt", AsyncMock())

        assert result.exited_clean

    async def test_run_summary_emitted_to_on_output(self) -> None:
        """ResultMessage metrics should emit a run summary to the output stream."""
        harness = ClaudeAgentSdkHarness()
        capture, received = make_output_capture()

        async def mock_query(prompt: str, options: Any) -> Any:
            yield make_result_message(
                result="done",
                total_cost_usd=1.23,
                model_usage=_model_usage("claude-opus-5", 500, 800, 1000, 500),
                duration_ms=15000,
                num_turns=5,
            )

        with patch_sdk_client(mock_query):
            await _run(harness, "test prompt", capture)

        combined = "".join(received)
        assert "[block:summary]" in combined
        assert "$1.23" in combined
        assert "turns: 5" in combined
        # input_tokens should be total: 500 + 500 + 1000 = 2000 = "2k"
        assert "2k in (1k cached)" in combined

    async def test_user_message_parent_tool_use_id_forwarded(self) -> None:
        """parent_tool_use_id from UserMessage should be forwarded to sink.block()."""
        harness = ClaudeAgentSdkHarness()
        sink = AsyncMock()

        async def mock_query(prompt: str, options: Any) -> Any:
            # Register tool name via StreamEvent first
            yield _make_stream_event(
                {
                    "type": "content_block_start",
                    "content_block": {"type": "tool_use", "name": "Agent", "id": "tu-agent"},
                },
            )
            yield _make_stream_event(
                {
                    "type": "content_block_delta",
                    "delta": {
                        "type": "input_json_delta",
                        "partial_json": '{"name": "researcher"}',
                    },
                },
            )
            yield _make_stream_event({"type": "content_block_stop"})
            # UserMessage with parent_tool_use_id from subagent context
            yield _make_user_message_with_tool_result(
                "tu-sub-1", "search results", is_error=False, parent_tool_use_id="tu-agent"
            )
            yield make_result_message()

        with patch_sdk_client(mock_query):
            await _run(harness, "test prompt", sink)

        # The subagent tool result should carry parent_tool_use_id
        sub_events = _events_with_parent(sink, "tu-agent")
        assert len(sub_events) > 0, (
            f"No emit() calls with parent_tool_use_id='tu-agent'. "
            f"All events: {_emitted_events(sink)!r}"
        )

    async def test_agent_tool_call_resolves_label_from_subagent_type(self) -> None:
        """Agent tool's tool_name should be rewritten to 'subagent_type: description'
        so the dashboard shows which subagent spawned instead of the raw 'Agent'."""
        harness = ClaudeAgentSdkHarness()
        sink = AsyncMock()

        async def mock_query(prompt: str, options: Any) -> Any:
            yield _make_stream_event(
                {
                    "type": "content_block_start",
                    "content_block": {"type": "tool_use", "name": "Agent", "id": "tu-a"},
                },
            )
            yield _make_stream_event(
                {
                    "type": "content_block_delta",
                    "delta": {
                        "type": "input_json_delta",
                        "partial_json": (
                            '{"subagent_type": "researcher",'
                            ' "description": "Check Hormuz", "prompt": "..."}'
                        ),
                    },
                },
            )
            yield _make_stream_event({"type": "content_block_stop"})
            yield make_result_message()

        with patch_sdk_client(mock_query):
            await _run(harness, "test prompt", sink)

        tool_call_names = [
            e.tool_name
            for e in _emitted_events(sink)
            if isinstance(e, ToolCallEvent) and e.tool_call_id == "tu-a"
        ]
        assert tool_call_names == ["researcher: Check Hormuz"]

    async def test_agent_tool_call_resolves_label_without_description(self) -> None:
        """Agent tool with only subagent_type should use that as the label."""
        harness = ClaudeAgentSdkHarness()
        sink = AsyncMock()

        async def mock_query(prompt: str, options: Any) -> Any:
            yield _make_stream_event(
                {
                    "type": "content_block_start",
                    "content_block": {"type": "tool_use", "name": "Agent", "id": "tu-a"},
                },
            )
            yield _make_stream_event(
                {
                    "type": "content_block_delta",
                    "delta": {
                        "type": "input_json_delta",
                        "partial_json": '{"subagent_type": "event_analyst", "prompt": "..."}',
                    },
                },
            )
            yield _make_stream_event({"type": "content_block_stop"})
            yield make_result_message()

        with patch_sdk_client(mock_query):
            await _run(harness, "test prompt", sink)

        tool_call_names = [
            e.tool_name
            for e in _emitted_events(sink)
            if isinstance(e, ToolCallEvent) and e.tool_call_id == "tu-a"
        ]
        assert tool_call_names == ["event_analyst"]

    async def test_agent_tool_result_uses_resolved_label(self) -> None:
        """The Agent tool's tool_result must use the same resolved label as
        its tool_call. Previously, the AssistantMessage handler re-wrote
        ``stream.tool_names[block.id] = block.name`` unconditionally,
        clobbering the resolved label ("researcher: X") back to the raw
        ``"Agent"`` — so the result rendered ``↩ Agent`` while the call
        rendered ``⚙︎ researcher: X``."""
        harness = ClaudeAgentSdkHarness()
        sink = AsyncMock()

        async def mock_query(prompt: str, options: Any) -> Any:
            from claude_agent_sdk import AssistantMessage, ToolUseBlock

            # Parent agent's Agent tool call streams as content_block events
            yield _make_stream_event(
                {
                    "type": "content_block_start",
                    "content_block": {"type": "tool_use", "name": "Agent", "id": "tu-a"},
                },
            )
            yield _make_stream_event(
                {
                    "type": "content_block_delta",
                    "delta": {
                        "type": "input_json_delta",
                        "partial_json": (
                            '{"subagent_type": "researcher", '
                            '"description": "Verify X", "prompt": "..."}'
                        ),
                    },
                },
            )
            yield _make_stream_event({"type": "content_block_stop"})
            # Then the parent's AssistantMessage arrives with the same
            # ToolUseBlock — the handler previously clobbered the name.
            yield AssistantMessage(
                content=[
                    ToolUseBlock(
                        id="tu-a",
                        name="Agent",
                        input={
                            "subagent_type": "researcher",
                            "description": "Verify X",
                            "prompt": "...",
                        },
                    ),
                ],
                model="test",
                parent_tool_use_id=None,
                error=None,
            )
            # The Agent's tool_result arrives later as a UserMessage
            yield _make_user_message_with_tool_result(
                tool_use_id="tu-a",
                content="subagent summary",
            )
            yield make_result_message()

        with patch_sdk_client(mock_query):
            await _run(harness, "test prompt", sink)

        # The tool_result for tu-a should keep the resolved label, not the raw "Agent".
        result_names = [
            e.tool_name
            for e in _emitted_events(sink)
            if isinstance(e, ToolResultEvent) and e.tool_call_id == "tu-a"
        ]
        assert result_names == ["researcher: Verify X"]

    async def test_assistant_message_subagent_content_stored(self) -> None:
        """AssistantMessage with parent_tool_use_id should store content blocks."""
        harness = ClaudeAgentSdkHarness()
        sink = AsyncMock()

        async def mock_query(prompt: str, options: Any) -> Any:
            from claude_agent_sdk import AssistantMessage, TextBlock, ThinkingBlock, ToolUseBlock

            # Subagent assistant message with thinking + text + tool call
            yield AssistantMessage(
                content=[
                    ThinkingBlock(thinking="analyzing markets", signature="sig"),
                    TextBlock(text="found opportunity"),
                    ToolUseBlock(id="tu-sub-call", name="get_quote", input={"symbol": "SPY"}),
                ],
                model="test",
                parent_tool_use_id="tu-agent-1",
                error=None,
            )
            yield make_result_message()

        with patch_sdk_client(mock_query):
            await _run(harness, "test prompt", sink)

        # All three content blocks should be stored with parent_tool_use_id.
        ptid_events = _events_with_parent(sink, "tu-agent-1")
        assert len(ptid_events) >= 3, (
            f"Expected >= 3 events with parent_tool_use_id='tu-agent-1', got {len(ptid_events)}. "
            f"All events: {_emitted_events(sink)!r}"
        )

    async def test_assistant_message_main_agent_no_extra_events(self) -> None:
        """AssistantMessage without parent_tool_use_id should NOT store extra events."""
        harness = ClaudeAgentSdkHarness()
        sink = AsyncMock()

        async def mock_query(prompt: str, options: Any) -> Any:
            yield _make_assistant_message("main agent thinking")
            yield make_result_message(result="done")

        with patch_sdk_client(mock_query):
            await _run(harness, "test prompt", sink)

        # Main agent AssistantMessage should NOT produce events with parent_tool_use_id
        # (those come from StreamEvents). Only the summary block from ResultMessage.
        ptid_events = [e for e in _emitted_events(sink) if split_metadata(e)[2]]
        assert len(ptid_events) == 0, (
            f"Main agent AssistantMessage should not produce parent_tool_use_id events, "
            f"got: {ptid_events!r}"
        )

    async def test_subagent_stream_events_and_assistant_message_no_duplication(self) -> None:
        """StreamEvents + AssistantMessage for the same subagent turn should not duplicate."""
        harness = ClaudeAgentSdkHarness()
        sink = AsyncMock()

        async def mock_query(prompt: str, options: Any) -> Any:
            from claude_agent_sdk import AssistantMessage, TextBlock

            # StreamEvents for subagent text (captured by _handle_stream_event)
            yield _make_stream_event(
                {
                    "type": "content_block_start",
                    "content_block": {"type": "text"},
                },
                parent_tool_use_id="tu-agent-1",
            )
            yield _make_stream_event(
                {
                    "type": "content_block_delta",
                    "delta": {"type": "text_delta", "text": "subagent output"},
                },
                parent_tool_use_id="tu-agent-1",
            )
            yield _make_stream_event(
                {"type": "content_block_stop"},
                parent_tool_use_id="tu-agent-1",
            )
            # AssistantMessage for same subagent turn (the complete message)
            yield AssistantMessage(
                content=[TextBlock(text="subagent output")],
                model="test",
                parent_tool_use_id="tu-agent-1",
                error=None,
            )
            yield make_result_message()

        with patch_sdk_client(mock_query):
            await _run(harness, "test prompt", sink)

        # StreamEvent produces 1 TEXT block, AssistantMessage produces another = 2.
        # If the SDK actually emits both, this test documents the duplication.
        # Update this assertion if deduplication is added.
        ptid_blocks = _events_with_parent(sink, "tu-agent-1")
        assert len(ptid_blocks) == 2, (
            f"Expected 2 events (stream + message) with parent_tool_use_id='tu-agent-1', "
            f"got {len(ptid_blocks)}. All events: {_emitted_events(sink)!r}"
        )

    async def test_parent_tool_use_id_forwarded_to_sink(self) -> None:
        """parent_tool_use_id from stream events should be forwarded to sink.block()."""
        harness = ClaudeAgentSdkHarness()
        sink = AsyncMock()

        async def mock_query(prompt: str, options: Any) -> Any:
            yield _make_stream_event(
                {
                    "type": "content_block_start",
                    "content_block": {"type": "tool_use", "name": "get_quote", "id": "tu-42"},
                },
                parent_tool_use_id="ptuid-42",
            )
            yield _make_stream_event(
                {
                    "type": "content_block_delta",
                    "delta": {"type": "input_json_delta", "partial_json": '{"symbol": "AAPL"}'},
                },
                parent_tool_use_id="ptuid-42",
            )
            yield _make_stream_event(
                {"type": "content_block_stop"},
                parent_tool_use_id="ptuid-42",
            )
            yield make_result_message()

        with patch_sdk_client(mock_query):
            await _run(harness, "test prompt", sink)

        # Verify a ToolCallEvent was emitted with parent_tool_use_id="ptuid-42".
        tool_calls = [e for e in _emitted_events(sink) if isinstance(e, ToolCallEvent)]
        assert len(tool_calls) > 0, "No ToolCallEvent emitted"
        assert any(e.parent_tool_use_id == "ptuid-42" for e in tool_calls), (
            f"parent_tool_use_id not forwarded. Events: {tool_calls!r}"
        )

    async def test_complete_returns_result(self) -> None:
        """complete() returns the message's result, run from the server's own
        working directory."""
        harness = ClaudeAgentSdkHarness()

        async def mock_query(prompt: str, options: Any) -> Any:
            assert options.cwd is None
            yield make_result_message(result="answer")

        with patch("claude_agent_sdk.query", side_effect=mock_query):
            result = await harness.complete("test prompt", spawn=UNCONFINED)

        assert result.text == "answer"

    async def test_complete_success_never_clears_a_cap(self) -> None:
        """A completion's success can be its cheap model's alone — the account's cap
        streak stays for a real run to clear."""
        from datetime import UTC, datetime

        from printer.support.credentials import Credential, Credentials

        cred = Credential(token="sk-ant-a", label="a")
        credentials = Credentials(cred)
        await credentials.mark_rate_limited(cred, now=datetime(2026, 1, 1, tzinfo=UTC))
        harness = ClaudeAgentSdkHarness(credentials=credentials)

        async def mock_query(prompt: str, options: Any) -> Any:
            yield make_result_message(result="answer")

        with patch("claude_agent_sdk.query", side_effect=mock_query):
            assert (await harness.complete("test prompt", spawn=UNCONFINED)).text == "answer"

        assert cred.consecutive_caps == 1
        assert cred.cooldown_until is not None

    async def test_complete_sends_no_tools(self) -> None:
        """A one-shot completion has one turn and nothing to call, so no tool
        definition rides on its request."""
        harness = ClaudeAgentSdkHarness()
        seen: list[Any] = []

        async def mock_query(prompt: str, options: Any) -> Any:
            seen.append(options)
            yield make_result_message(result="answer")

        with patch("claude_agent_sdk.query", side_effect=mock_query):
            result = await harness.complete("test prompt", spawn=UNCONFINED)

        assert seen[0].tools == []
        assert result.text == "answer"

    async def test_complete_timeout_raises(self) -> None:
        """A completion that runs out its budget says so instead of passing for
        an empty answer."""
        harness = ClaudeAgentSdkHarness()

        async def mock_query(prompt: str, options: Any) -> Any:
            raise TimeoutError("Timeout")
            yield  # Never reached, but needed for async generator

        with (
            patch("claude_agent_sdk.query", side_effect=mock_query),
            pytest.raises(TimeoutError, match=r"No answer within \d+\.\ds"),
        ):
            await harness.complete("test prompt", spawn=UNCONFINED)

    async def test_complete_error_result_raises_the_provider_text(self) -> None:
        """An error result carries the provider's message in ``result`` — the
        reason the call failed, never the model's answer."""
        harness = ClaudeAgentSdkHarness()

        async def mock_query(prompt: str, options: Any) -> Any:
            yield make_result_message(
                result="Your organization has disabled Claude subscription access",
                is_error=True,
            )

        with (
            patch("claude_agent_sdk.query", side_effect=mock_query),
            pytest.raises(RuntimeError, match=r"^Your organization has disabled"),
        ):
            await harness.complete("test prompt", spawn=UNCONFINED)

    async def test_complete_sdk_error_raises(self) -> None:
        harness = ClaudeAgentSdkHarness()

        async def mock_query(prompt: str, options: Any) -> Any:
            raise RuntimeError("Error")
            yield  # Never reached, but needed for async generator

        with (
            patch("claude_agent_sdk.query", side_effect=mock_query),
            pytest.raises(RuntimeError, match="Error"),
        ):
            await harness.complete("test prompt", spawn=UNCONFINED)

    async def test_complete_answer_survives_a_failed_exit(self) -> None:
        """An answer that arrived counts even when the CLI then exits badly."""
        from claude_agent_sdk import ResultError

        harness = ClaudeAgentSdkHarness()

        async def mock_query(prompt: str, options: Any) -> Any:
            yield make_result_message(result="relevant")
            raise ResultError("exit 1")

        with patch("claude_agent_sdk.query", side_effect=mock_query):
            result = await harness.complete("test prompt", spawn=UNCONFINED)

        assert result.text == "relevant"

    async def test_complete_without_a_result_raises(self) -> None:
        harness = ClaudeAgentSdkHarness()

        async def mock_query(prompt: str, options: Any) -> Any:
            return
            yield  # Never reached, but needed for async generator

        with (
            patch("claude_agent_sdk.query", side_effect=mock_query),
            pytest.raises(RuntimeError, match="Claude CLI ended without a result"),
        ):
            await harness.complete("test prompt", spawn=UNCONFINED)

    async def test_capped_probe_records_a_failed_run(self, tracking_store: TrackingStore) -> None:
        """A probe on a capped account (the SDK's 429 sequence) is recorded failed with
        the cap text, fails open, and leaves the cap streak to real runs."""
        from claude_agent_sdk import ResultError

        from printer.agents.role_run import run_tracked_completion
        from printer.support.admission import CompletionPool
        from printer.support.credentials import Credential, Credentials

        cap_text = "You've hit your weekly limit · resets 7pm (UTC)"
        cred = Credential(token="sk-ant-a", label="a")
        harness = ClaudeAgentSdkHarness(credentials=Credentials(cred))

        async def mock_query(prompt: str, options: Any) -> Any:
            yield _make_assistant_message_with_error("rate_limit")
            yield make_result_message(result=cap_text, is_error=True, api_error_status=429)
            raise ResultError("exit 1")

        with patch("claude_agent_sdk.query", side_effect=mock_query):
            answer = await run_tracked_completion(
                store=tracking_store,
                harness=harness,
                role=AgentRole.WEB_PROBE,
                run_context=make_run_context(),
                prompt="classify this",
                timeout=30,
                stored_prompt="web probe",
                log=structlog.get_logger(),
                fail_log="web_probe_failed",
                pool=CompletionPool(2),
                settings=make_settings(),
            )

        assert answer is None
        [run] = await tracking_store.list_agent_runs(limit=5)
        assert (run["status"], run["error"]) == ("failed", cap_text)
        assert cred.consecutive_caps == 0


class TestSilenceBehindPendingTasks:
    """A run waiting on its own Monitor or command is silent by design, so its
    own timeout bounds the wait. The stall clock runs the rest of the time,
    with a subagent out included."""

    _STALL = 0.1
    _SILENCE = 4 * _STALL

    async def _run(
        self,
        monkeypatch: pytest.MonkeyPatch,
        mock_query: Any,
        capture: Any,
        *,
        timeout: float | None = 5,
        stall_timeout: float = _STALL,
        output: Any | None = None,
    ) -> Any:
        import printer.harnesses.claude_agent_sdk as sdk_mod

        monkeypatch.setattr(sdk_mod, "STALL_TIMEOUT", stall_timeout)
        with patch_sdk_client(mock_query):
            return await asyncio.wait_for(
                ClaudeAgentSdkHarness().run(
                    "p",
                    SAMPLE_MCP,
                    SAMPLE_SESSION_ID,
                    output=output if output is not None else AsyncMock(),
                    output_model=CycleReport,
                    output_capture=capture,
                    timeout=timeout,
                    spawn=UNCONFINED,
                ),
                timeout=10,
            )

    async def test_silence_behind_a_pending_task_is_not_a_stall(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Regression: a cycle sat 595.7s with no event behind a 20-minute
        Monitor: an agent that waits by starting a task and ending its turn gets
        nothing until the task reports."""
        from printer.mcp.run_context import OutputCapture

        capture = OutputCapture()
        report = CycleReport(summary="s", next_cycle_plan="n", wait_seconds=300)

        async def mock_query(prompt: str, options: Any) -> Any:
            yield _make_task_started("monitor-1", "local_bash")
            await asyncio.sleep(self._SILENCE)  # covered by the start message alone
            yield make_result_message(result="waiting on the monitor", num_turns=2)
            await asyncio.sleep(self._SILENCE)
            yield _make_task_notification("monitor-1", summary="new low")
            capture.value = report
            yield make_result_message(result="submitted")

        result = await self._run(monkeypatch, mock_query, capture)

        assert result.exited_clean
        assert result.structured_output is report

    async def test_the_same_silence_with_nothing_pending_still_stalls(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from printer.mcp.run_context import OutputCapture

        capture = OutputCapture()

        async def mock_query(prompt: str, options: Any) -> Any:
            yield make_result_message(result="thinking it over", num_turns=2)
            await asyncio.sleep(self._SILENCE)
            capture.value = CycleReport(summary="s", next_cycle_plan="n", wait_seconds=300)
            yield make_result_message(result="submitted")

        result = await self._run(monkeypatch, mock_query, capture)

        assert not result.exited_clean
        assert "stalled" in result.error
        assert capture.value is None

    async def test_stall_clock_resumes_when_the_last_task_ends(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from claude_agent_sdk.types import TaskUpdatedMessage

        from printer.mcp.run_context import OutputCapture

        waited_on_the_second_task = False

        async def mock_query(prompt: str, options: Any) -> Any:
            nonlocal waited_on_the_second_task
            yield _make_task_started("monitor-1", "local_bash")
            yield _make_task_started("command-1", "local_bash")
            yield TaskUpdatedMessage(
                subtype="task_updated",
                data={},
                task_id="monitor-1",
                patch={"status": "killed"},
                status="killed",
            )
            await asyncio.sleep(self._SILENCE)  # the command is still out
            waited_on_the_second_task = True
            yield _make_task_notification("command-1")
            await asyncio.sleep(30)

        result = await self._run(monkeypatch, mock_query, OutputCapture())

        assert waited_on_the_second_task
        assert not result.exited_clean
        assert "stalled" in result.error

    @pytest.mark.parametrize("command_also_out", [False, True])
    async def test_silence_behind_only_a_subagent_still_stalls(
        self, monkeypatch: pytest.MonkeyPatch, command_also_out: bool
    ) -> None:
        """A working subagent, foreground or background, puts a message on the
        parent stream at every step, so silence behind one is a hang. A command
        out beside it makes the silence expected again."""
        from printer.mcp.run_context import OutputCapture

        capture = OutputCapture()
        report = CycleReport(summary="s", next_cycle_plan="n", wait_seconds=300)

        async def mock_query(prompt: str, options: Any) -> Any:
            yield _make_task_started("agent-1", "local_agent")
            if command_also_out:
                yield _make_task_started("command-1", "local_bash")
            await asyncio.sleep(self._SILENCE)
            capture.value = report
            yield make_result_message(result="submitted")

        result = await self._run(monkeypatch, mock_query, capture)

        if command_also_out:
            assert result.exited_clean
            assert result.structured_output is report
        else:
            assert not result.exited_clean
            assert "stalled" in result.error

    async def test_a_task_of_an_unknown_type_is_waited_on(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Only a subagent is known to report as it works. A cycle cut while its
        task was still running costs more than a hang the run timeout ends."""
        from printer.mcp.run_context import OutputCapture

        capture = OutputCapture()
        report = CycleReport(summary="s", next_cycle_plan="n", wait_seconds=300)

        async def mock_query(prompt: str, options: Any) -> Any:
            yield _make_task_started("task-1", "a_type_not_seen_yet")
            await asyncio.sleep(self._SILENCE)
            capture.value = report
            yield make_result_message(result="submitted")

        result = await self._run(monkeypatch, mock_query, capture)

        assert result.exited_clean
        assert result.structured_output is report

    async def test_the_run_timeout_bounds_the_wait(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from printer.mcp.run_context import OutputCapture

        async def mock_query(prompt: str, options: Any) -> Any:
            yield _make_task_started("monitor-1", "local_bash")
            await asyncio.sleep(30)

        result = await self._run(monkeypatch, mock_query, OutputCapture(), timeout=self._SILENCE)

        assert result.error_type == "timeout"

    async def test_a_run_with_no_timeout_keeps_the_stall_clock(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Nothing else would end a silent run that has no timeout of its own."""
        from printer.mcp.run_context import OutputCapture

        async def mock_query(prompt: str, options: Any) -> Any:
            yield _make_task_started("monitor-1", "local_bash")
            await asyncio.sleep(30)

        result = await self._run(monkeypatch, mock_query, OutputCapture(), timeout=None)

        assert not result.exited_clean
        assert "stalled" in result.error

    async def test_a_message_is_handled_on_a_fresh_deadline(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A message is progress when it arrives: handling it must not run on
        what was left of the previous deadline. Raising the limit between two
        messages stands in for one that lands late in the window, which would
        otherwise need a race between two timers."""
        import printer.harnesses.claude_agent_sdk as sdk_mod
        from printer.mcp.run_context import OutputCapture

        capture = OutputCapture()
        report = CycleReport(summary="s", next_cycle_plan="n", wait_seconds=300)

        async def slow_tool_result(event: CycleEvent) -> None:
            if isinstance(event, ToolResultEvent):
                await asyncio.sleep(self._SILENCE)  # outlasts the previous deadline

        async def mock_query(prompt: str, options: Any) -> Any:
            yield _make_assistant_message("early")
            monkeypatch.setattr(sdk_mod, "STALL_TIMEOUT", 30)
            yield _make_user_message_with_tool_result()
            capture.value = report
            yield make_result_message(result="submitted")

        output = AsyncMock()
        output.emit.side_effect = slow_tool_result
        result = await self._run(monkeypatch, mock_query, capture, output=output)

        assert result.exited_clean
        assert result.structured_output is report

    @pytest.mark.parametrize("task_started_first", [True, False])
    async def test_wrap_up_clock_outranks_a_pending_task(
        self, monkeypatch: pytest.MonkeyPatch, task_started_first: bool
    ) -> None:
        """A report submitted with a Monitor still running ends the run on the
        wrap-up clock, task or no task."""
        import printer.harnesses.claude_agent_sdk as sdk_mod
        from printer.mcp.run_context import OutputCapture

        monkeypatch.setattr(sdk_mod, "POST_SUBMIT_GRACE", 0.05)
        capture = OutputCapture()
        report = CycleReport(summary="submitted", next_cycle_plan="n", wait_seconds=300)

        async def mock_query(prompt: str, options: Any) -> Any:
            if task_started_first:
                yield _make_task_started("monitor-1", "local_bash")
            capture.value = report
            yield _make_assistant_message("Cycle complete.")
            if not task_started_first:
                yield _make_task_started("monitor-1", "local_bash")
            await asyncio.sleep(3600)

        # The real stall limit: only the wrap-up clock can end this run early.
        result = await self._run(monkeypatch, mock_query, capture, stall_timeout=900)

        assert result.exited_clean
        assert result.structured_output is report


class TestSubmitOutputEnforcement:
    """The submit_output path: an output_model comes with an output_capture slot (the
    MCP path); the read loop re-prompts until the agent submits, and the validated
    value comes from OutputCapture. The native output_format channel is never used:
    a run without a model is raw text, and half-setting the pair raises."""

    async def test_enforce_reads_capture_and_disables_output_format(self) -> None:
        from printer.mcp.run_context import OutputCapture

        harness = ClaudeAgentSdkHarness()
        report = CycleReport(summary="via submit", next_cycle_plan="n", wait_seconds=120)
        capture = OutputCapture(value=report)
        seen: dict[str, Any] = {}

        async def mock_query(prompt: str, options: Any) -> Any:
            seen["options"] = options
            yield _make_assistant_message("done")
            # Native channel is OFF, so the ResultMessage carries no structured_output;
            # the value must come from OutputCapture (set by the submit_output tool).
            yield make_result_message(result="done")

        with patch_sdk_client(mock_query):
            result = await harness.run(
                "p",
                SAMPLE_MCP,
                SAMPLE_SESSION_ID,
                output=AsyncMock(),
                output_model=CycleReport,
                output_capture=capture,
                spawn=UNCONFINED,
            )

        assert result.exited_clean
        assert result.structured_output is report  # from OutputCapture, not ResultMessage
        opts = seen["options"]
        assert opts.output_format is None  # leak-prone native channel disabled
        assert "Stop" not in (opts.hooks or {})  # enforced in the read loop, not a Stop hook

    async def test_capture_without_output_model_raises(self) -> None:
        """A slot without a model has no shape to ask the agent for: a wiring bug."""
        from printer.mcp.run_context import OutputCapture

        harness = ClaudeAgentSdkHarness()

        async def mock_query(prompt: str, options: Any) -> Any:
            yield make_result_message(result="x")

        with (
            patch_sdk_client(mock_query),
            pytest.raises(RuntimeError, match="output_model"),
        ):
            await harness.run(
                "p",
                SAMPLE_MCP,
                SAMPLE_SESSION_ID,
                output=AsyncMock(),
                output_capture=OutputCapture(),  # but no output_model
                spawn=UNCONFINED,
            )

    async def test_output_model_without_capture_raises(self) -> None:
        """output_model set without an output_capture slot is a wiring bug — structured
        output was requested but submit_output is unreachable. Fail loud rather than
        silently using the native channel."""
        harness = ClaudeAgentSdkHarness()

        async def mock_query(prompt: str, options: Any) -> Any:
            yield make_result_message(result="x")

        with (
            patch_sdk_client(mock_query),
            pytest.raises(RuntimeError, match="output_capture"),
        ):
            await harness.run(
                "p",
                SAMPLE_MCP,
                SAMPLE_SESSION_ID,
                output=AsyncMock(),
                output_model=CycleReport,  # but no output_capture
                spawn=UNCONFINED,
            )

    async def test_enforce_missing_output_reports_missing_output(self) -> None:
        from printer.mcp.run_context import OutputCapture

        harness = ClaudeAgentSdkHarness()
        capture = OutputCapture()  # agent never submits → value stays None

        async def mock_query(prompt: str, options: Any) -> Any:
            yield _make_assistant_message("forgot to submit")
            yield make_result_message(result="forgot")

        with patch_sdk_client(mock_query):
            result = await harness.run(
                "p",
                SAMPLE_MCP,
                SAMPLE_SESSION_ID,
                output=AsyncMock(),
                output_model=CycleReport,
                output_capture=capture,
                spawn=UNCONFINED,
            )

        assert not result.exited_clean
        assert result.exit_code == 1
        assert result.error_type == "missing_output"
        assert result.structured_output is None

    async def test_no_output_model_runs_raw_text(self) -> None:
        """A run without a model asks for no output format and no submit_output, and
        returns the agent's text."""
        harness = ClaudeAgentSdkHarness()
        seen: dict[str, Any] = {}

        async def mock_query(prompt: str, options: Any) -> Any:
            seen["options"] = options
            yield make_result_message(result="plain answer")

        with patch_sdk_client(mock_query):
            result = await harness.run(
                "p",
                SAMPLE_MCP,
                SAMPLE_SESSION_ID,
                output=AsyncMock(),
                system_prompt="Be brief.",
                output_model=None,
                spawn=UNCONFINED,
            )

        assert result.exited_clean
        assert result.output == "plain answer"
        assert result.structured_output is None
        opts = seen["options"]
        assert opts.output_format is None
        assert opts.system_prompt == "Be brief."

    async def test_unsubmitted_result_with_background_tasks_keeps_the_run_open(self) -> None:
        """A turn ending while a native subagent runs is a wait, not a missed
        submit: no re-prompt, keep reading until the task lands and the next
        turn submits."""
        from printer.mcp.run_context import OutputCapture

        harness = ClaudeAgentSdkHarness()
        capture = OutputCapture()
        report = CycleReport(summary="s", next_cycle_plan="n", wait_seconds=300)
        queries: list[str] = []

        async def mock_query(prompt: str, options: Any) -> Any:
            yield _make_task_started()
            yield make_result_message(result="waiting on the researcher", num_turns=2)
            assert queries == ["p"]  # no re-prompt while the task is pending
            yield _make_task_notification(summary="found it")
            capture.value = report
            yield make_result_message(result="submitted", num_turns=1)

        with patch_sdk_client(mock_query, on_query=queries.append):
            result = await harness.run(
                "p",
                SAMPLE_MCP,
                SAMPLE_SESSION_ID,
                output=AsyncMock(),
                output_model=CycleReport,
                output_capture=capture,
                spawn=UNCONFINED,
            )

        assert result.exited_clean
        assert result.structured_output is report
        assert queries == ["p"]

    async def test_unsubmitted_result_after_task_completion_reprompts(self) -> None:
        """Once the task has landed, an unsubmitted result is an ordinary miss:
        the loop re-prompts instead of waiting for a turn the CLI won't start."""
        from printer.harnesses.base import continuation_prompt
        from printer.mcp.run_context import OutputCapture

        harness = ClaudeAgentSdkHarness()
        capture = OutputCapture()
        report = CycleReport(summary="s", next_cycle_plan="n", wait_seconds=300)
        queries: list[str] = []

        async def mock_query(prompt: str, options: Any) -> Any:
            yield _make_task_started()
            yield _make_task_notification()
            yield make_result_message(result="forgot to submit", num_turns=2)
            assert queries[-1] == continuation_prompt()
            capture.value = report
            yield make_result_message(result="submitted", num_turns=1)

        with patch_sdk_client(mock_query, on_query=queries.append):
            result = await harness.run(
                "p",
                SAMPLE_MCP,
                SAMPLE_SESSION_ID,
                output=AsyncMock(),
                output_model=CycleReport,
                output_capture=capture,
                spawn=UNCONFINED,
            )

        assert result.exited_clean
        assert result.structured_output is report
        assert len(queries) == 2

    async def test_task_landing_late_in_the_turn_lets_the_cli_run_the_next(self) -> None:
        """The last task lands just before an unsubmitted result: the CLI starts
        the notification turn itself (no idle between the results), so a
        re-prompt would queue a stray extra turn."""
        from printer.mcp.run_context import OutputCapture

        harness = ClaudeAgentSdkHarness()
        capture = OutputCapture()
        report = CycleReport(summary="s", next_cycle_plan="n", wait_seconds=300)
        queries: list[str] = []

        async def mock_query(prompt: str, options: Any) -> Any:
            yield _make_system_message("session_state_changed", {"state": "running"})
            yield _make_task_started()
            yield _make_task_notification(summary="found it")
            yield make_result_message(result="waiting", num_turns=2)
            yield make_result_message(result="read the report", num_turns=1)
            assert queries == ["p"]
            capture.value = report
            yield make_result_message(result="submitted", num_turns=1)

        with patch_sdk_client(mock_query, on_query=queries.append):
            result = await harness.run(
                "p",
                SAMPLE_MCP,
                SAMPLE_SESSION_ID,
                output=AsyncMock(),
                output_model=CycleReport,
                output_capture=capture,
                spawn=UNCONFINED,
            )

        assert result.exited_clean
        assert result.structured_output is report
        assert queries == ["p"]

    async def test_unsubmitted_result_reprompts_once_the_cli_is_idle(self) -> None:
        from printer.harnesses.base import continuation_prompt
        from printer.mcp.run_context import OutputCapture

        harness = ClaudeAgentSdkHarness()
        capture = OutputCapture()
        report = CycleReport(summary="s", next_cycle_plan="n", wait_seconds=300)
        queries: list[str] = []

        async def mock_query(prompt: str, options: Any) -> Any:
            yield _make_system_message("session_state_changed", {"state": "running"})
            yield make_result_message(result="forgot to submit", num_turns=2)
            assert queries == ["p"]  # owed, not yet paid: the CLI may still be running
            yield _make_system_message("session_state_changed", {"state": "idle"})
            assert queries == ["p", continuation_prompt()]
            yield _make_system_message("session_state_changed", {"state": "running"})
            capture.value = report
            yield make_result_message(result="submitted", num_turns=1)

        with patch_sdk_client(mock_query, on_query=queries.append):
            result = await harness.run(
                "p",
                SAMPLE_MCP,
                SAMPLE_SESSION_ID,
                output=AsyncMock(),
                output_model=CycleReport,
                output_capture=capture,
                spawn=UNCONFINED,
            )

        assert result.exited_clean
        assert result.structured_output is report

    async def test_idle_reported_before_the_result_still_reprompts(self) -> None:
        from printer.harnesses.base import continuation_prompt
        from printer.mcp.run_context import OutputCapture

        harness = ClaudeAgentSdkHarness()
        capture = OutputCapture()
        report = CycleReport(summary="s", next_cycle_plan="n", wait_seconds=300)
        queries: list[str] = []

        async def mock_query(prompt: str, options: Any) -> Any:
            yield _make_system_message("session_state_changed", {"state": "running"})
            yield _make_system_message("session_state_changed", {"state": "idle"})
            yield make_result_message(result="forgot to submit", num_turns=2)
            assert queries == ["p", continuation_prompt()]
            capture.value = report
            yield make_result_message(result="submitted", num_turns=1)

        with patch_sdk_client(mock_query, on_query=queries.append):
            result = await harness.run(
                "p",
                SAMPLE_MCP,
                SAMPLE_SESSION_ID,
                output=AsyncMock(),
                output_model=CycleReport,
                output_capture=capture,
                spawn=UNCONFINED,
            )

        assert result.exited_clean
        assert result.structured_output is report

    async def test_idle_with_background_work_pending_is_not_a_reprompt(self) -> None:
        """The CLI reports idle while a background shell still runs; the
        re-prompt waits for the turn the task's completion starts."""
        from printer.harnesses.base import continuation_prompt
        from printer.mcp.run_context import OutputCapture

        harness = ClaudeAgentSdkHarness()
        capture = OutputCapture()
        report = CycleReport(summary="s", next_cycle_plan="n", wait_seconds=300)
        queries: list[str] = []

        async def mock_query(prompt: str, options: Any) -> Any:
            yield _make_system_message("session_state_changed", {"state": "running"})
            yield _make_task_started("bash-1", "local_bash")
            yield make_result_message(result="waiting on the shell", num_turns=2)
            yield _make_system_message("session_state_changed", {"state": "idle"})
            assert queries == ["p"]
            yield _make_system_message("session_state_changed", {"state": "running"})
            yield _make_task_notification("bash-1", summary="done")
            yield make_result_message(result="still no report", num_turns=1)
            yield _make_system_message("session_state_changed", {"state": "idle"})
            assert queries == ["p", continuation_prompt()]
            capture.value = report
            yield make_result_message(result="submitted", num_turns=1)

        with patch_sdk_client(mock_query, on_query=queries.append):
            result = await harness.run(
                "p",
                SAMPLE_MCP,
                SAMPLE_SESSION_ID,
                output=AsyncMock(),
                output_model=CycleReport,
                output_capture=capture,
                spawn=UNCONFINED,
            )

        assert result.exited_clean
        assert result.structured_output is report

    async def test_prompts_are_verbatim_and_state_events_on(self) -> None:
        """Prompts inline third-party text, so @paths and /commands in it must
        stay inert; the read loop needs the CLI's running/idle events."""
        harness = ClaudeAgentSdkHarness()
        seen: dict[str, Any] = {}

        async def mock_query(prompt: str, options: Any) -> Any:
            seen["options"] = options
            yield make_result_message(result="done")

        with patch_sdk_client(mock_query):
            await _run(harness, "p", AsyncMock())
        run_options = seen["options"]
        with patch("claude_agent_sdk.query", side_effect=mock_query):
            await harness.complete("p", spawn=UNCONFINED)

        assert run_options.verbatim_prompts is True
        assert run_options.env["CLAUDE_CODE_EMIT_SESSION_STATE_EVENTS"] == "1"
        assert seen["options"].verbatim_prompts is True

    async def test_sessions_are_isolated_from_other_claude_sessions(self) -> None:
        """Agent runs and one-shot completions both refuse messages from other
        Claude sessions on the host, cannot fork onto their own bearer, and load
        no settings, hooks, CLAUDE.md or auto memory from the agent-writable
        workspace and ~/.claude."""
        harness = ClaudeAgentSdkHarness()
        seen: list[Any] = []

        async def mock_query(prompt: str, options: Any) -> Any:
            seen.append(options)
            yield make_result_message(result="done")

        with patch_sdk_client(mock_query):
            await _run(harness, "p", AsyncMock())
        with patch("claude_agent_sdk.query", side_effect=mock_query):
            await harness.complete("p", spawn=UNCONFINED)

        assert len(seen) == 2
        for options in seen:
            settings = json.loads(options.settings)
            assert settings["crossSessionInbound"] == "refuse"
            assert settings["autoMemoryEnabled"] is False
            assert options.setting_sources == []
            assert options.env["CLAUDE_CODE_FORK_SUBAGENT"] == "0"
            assert "ListAgents" in options.disallowed_tools
            assert "SendMessage" not in options.disallowed_tools
        assert "Agent(fork)" in seen[0].disallowed_tools


class TestResolveCli:
    """Which CLI the SDK spawns, decided and version-probed once per process."""

    def test_runs_once_per_process(self) -> None:
        """Constructing N harnesses must not re-probe the CLI N times."""
        with patch("pathlib.Path.is_file", return_value=True) as is_file:
            ClaudeAgentSdkHarness()
            ClaudeAgentSdkHarness()
        assert is_file.call_count == 1

    def test_external_cli_probed_once(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """CLAUDE_CLI_PATH names the binary the SDK spawns; one --version probe per process."""
        cli = tmp_path / "claude"
        cli.write_text("")
        monkeypatch.setenv(_CLI_PATH_ENV, str(cli))
        probe = MagicMock(stdout="9.9.9 (Claude Code)\n")
        with patch("printer.harnesses.claude_agent_sdk.subprocess.run", return_value=probe) as run:
            ClaudeAgentSdkHarness()
            ClaudeAgentSdkHarness()

        run.assert_called_once()
        assert run.call_args.args[0] == [str(cli), "--version"]

    def test_external_cli_missing_fails_fast(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A harness can't be built on a CLAUDE_CLI_PATH that isn't there."""
        monkeypatch.setenv(_CLI_PATH_ENV, str(tmp_path / "nope"))
        with pytest.raises(FileNotFoundError, match=_CLI_PATH_ENV):
            ClaudeAgentSdkHarness()

    def test_external_cli_below_the_floor_is_used_with_a_warning(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cli = tmp_path / "claude"
        cli.write_text("")
        monkeypatch.setenv(_CLI_PATH_ENV, str(cli))
        probe = MagicMock(stdout="2.1.100 (Claude Code)\n")
        with (
            patch("printer.harnesses.claude_agent_sdk.subprocess.run", return_value=probe),
            structlog.testing.capture_logs() as logs,
        ):
            resolved = resolve_cli()

        assert (resolved.path, resolved.source) == (cli, _CLI_PATH_ENV)
        [warning] = [log for log in logs if log["event"] == "claude_cli_below_minimum"]
        assert warning["cli_version"] == "2.1.100 (Claude Code)"
        assert {"CLAUDE_CLI_PATH", "claude-agent-sdk"} <= set(warning["hint"].split())

    def test_bundled_cli_from_source(self) -> None:
        from claude_agent_sdk._cli_version import __cli_version__

        cli = resolve_cli()

        assert (cli.path, cli.version, cli.source) == (
            bundled_cli_path(),
            __cli_version__,
            "bundled",
        )

    def test_no_bundled_cli_leaves_the_search_to_the_sdk(self) -> None:
        """A platform with no wheel installs the SDK without a binary: the SDK looks
        for a ``claude`` itself."""
        with patch("pathlib.Path.is_file", return_value=False):
            cli = resolve_cli()

        assert (cli.path, cli.version, cli.source) == (None, "", "unbundled")

    def test_bundled_cli_is_the_images_cli(self) -> None:
        """Dev runs the SDK's bundled CLI and the image its apt pin: one version."""
        import re

        from claude_agent_sdk._cli_version import __cli_version__

        from printer.support.paths import PROJECT_ROOT

        pinned = re.search(r"claude-code=([\d.]+)-", (PROJECT_ROOT / "Dockerfile").read_text())
        assert pinned is not None and pinned[1] == __cli_version__

    def test_bundled_cli_runs_the_default_models(self) -> None:
        """The pinned SDK's bundled CLI is at or above MIN_CLAUDE_CLI_VERSION, so a run
        from source never needs a CLI of its own."""
        from claude_agent_sdk._cli_version import __cli_version__

        floor = ".".join(str(p) for p in MIN_CLAUDE_CLI_VERSION)
        bundled = _parse_version(__cli_version__)
        assert bundled is not None, (
            "Couldn't read the version of the Claude Code CLI claude-agent-sdk bundles: "
            f"claude_agent_sdk._cli_version.__cli_version__ is {__cli_version__!r}."
        )
        assert bundled >= MIN_CLAUDE_CLI_VERSION, (
            f"claude-agent-sdk bundles Claude Code CLI {__cli_version__}, below "
            f"MIN_CLAUDE_CLI_VERSION {floor}. Bump claude-agent-sdk in pyproject.toml to a "
            "release bundling a CLI at or above the floor (and the Dockerfile's claude-code "
            "apt pin to that CLI), or keep the floor and the default models where they are "
            "until one ships."
        )


class TestParseCliVersion:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("2.1.219", (2, 1, 219)),
            ("2.1.219-beta.1", (2, 1, 219)),
            ("2.2", (2, 2)),
            ("", None),
            ("unknown", None),
        ],
    )
    def test_parses_leading_dotted_integers(
        self, raw: str, expected: tuple[int, ...] | None
    ) -> None:
        assert _parse_version(raw) == expected


class TestCompletionMetadata:
    def test_reports_model_usage_not_the_final_turn(self) -> None:
        # usage is final-turn-only; model_usage spans the run, matching total_cost_usd.
        msg = make_result_message(
            usage=_usage(10, 88, cache_read=34_917, cache_write=663),
            total_cost_usd=0.107,
            model_usage=_model_usage("claude-haiku-4-5", 70, 2_607, 149_615, 50_875),
        )
        meta = _usage_metadata(msg)
        assert meta["cost_usd"] == "0.107"
        assert meta["output_tokens"] == "2607"
        assert meta["cache_read_input_tokens"] == "149615"
        assert meta["cache_creation_input_tokens"] == "50875"
        assert meta["input_tokens"] == str(70 + 149_615 + 50_875)

    def test_sums_model_usage_across_models(self) -> None:
        # A run whose subagents used a different model than the parent.
        msg = make_result_message(
            total_cost_usd=2.0,
            model_usage=_model_usage("claude-opus-5", 10, 200, 9_000, 500)
            | _model_usage("claude-haiku-4-5", 5, 700, 4_000, 100),
        )
        meta = _usage_metadata(msg)
        assert meta["output_tokens"] == str(200 + 700)
        assert meta["input_tokens"] == str((10 + 9_000 + 500) + (5 + 4_000 + 100))

    def test_omits_token_keys_when_model_usage_absent(self) -> None:
        # Leave them NULL rather than record the final turn's numbers — a
        # wrong-scope value is indistinguishable downstream from a real one.
        msg = make_result_message(
            usage=_usage(10, 200, cache_read=9_000, cache_write=500), total_cost_usd=1.25
        )
        meta = _usage_metadata(msg)
        assert meta == {"cost_usd": "1.25"}


class TestUsageLedger:
    def test_keeps_input_as_the_fresh_slice(self) -> None:
        # estimate_claude_cost prices cache reads and writes separately, so the
        # tally must not pre-fold them into input_tokens.
        ledger = UsageLedger()
        ledger.add("claude-opus-5", ModelTally.from_usage(_usage(22, 5, 301_846, 152_860)))
        totals = ledger.totals()
        assert totals.input_tokens == 22
        assert totals.reported_input_tokens == 22 + 301_846 + 152_860

    def test_accumulates_across_turns_and_models(self) -> None:
        ledger = UsageLedger()
        ledger.add("claude-opus-5", ModelTally.from_usage(_usage(10, 1)))
        ledger.add("claude-opus-5", ModelTally.from_usage(_usage(5, 2)))
        ledger.add("claude-haiku-4-5", ModelTally.from_usage(_usage(100, 3)))
        totals = ledger.totals()
        assert totals.input_tokens == 115
        assert totals.output_tokens == 6

    def test_any_unpriced_model_leaves_the_run_unpriced(self) -> None:
        ledger = UsageLedger()
        assert ledger.cost() is None
        ledger.add("claude-opus-5", ModelTally.from_usage(_usage(1_000, 1_000)))
        assert ledger.cost() == estimate_claude_cost(
            "claude-opus-5",
            input_tokens=1_000,
            output_tokens=1_000,
            cache_read_tokens=0,
            cache_creation_tokens=0,
        )
        ledger.add("some-unknown-model", ModelTally.from_usage(_usage(1_000, 1_000)))
        assert ledger.cost() is None


class TestCostDivergenceWarning:
    """The CLI's reported cost against the run's tokens re-priced at list price."""

    @staticmethod
    async def _warnings(total_cost_usd: float, model_usage: dict[str, dict[str, int]]) -> list[str]:
        async def mock_query(prompt: str, options: Any) -> Any:
            yield make_result_message(total_cost_usd=total_cost_usd, model_usage=model_usage)

        with structlog.testing.capture_logs() as captured, patch_sdk_client(mock_query):
            await _run(ClaudeAgentSdkHarness(), "p", AsyncMock())
        return [log["event"] for log in captured if log["log_level"] == "warning"]

    async def test_a_cost_far_off_the_tokens_warns(self) -> None:
        # 1k in, 1k out on claude-opus-5 re-prices at $0.03.
        usage = _model_usage("claude-opus-5", 1_000, 1_000)
        assert await self._warnings(0.30, usage) == ["cost_token_scope_divergence"]

    async def test_a_model_without_a_price_row_stays_quiet(self) -> None:
        # The CLI prices the new model; the re-pricing would see only the helper's $0.0005.
        usage = _model_usage("claude-opus-9", 20_000, 100_000) | _model_usage(
            "claude-haiku-5-5", 2_000, 500
        )
        assert await self._warnings(3.10, usage) == []


class TestRateCard:
    """The list prices the cost-divergence check's ledger re-prices a run at."""

    @pytest.mark.parametrize(
        ("model", "rates"),
        [
            # (input, output, cache_read, cache_write) USD per MTok
            ("claude-fable-5-2", ("8.0", "40.0", "0.20", "10.0")),
            ("claude-fable-5-1", ("10.0", "50.0", "0.25", "12.50")),
            ("claude-opus-5", ("5.0", "25.0", "0.50", "6.25")),
            ("claude-opus-4-8", ("5.0", "25.0", "0.50", "6.25")),
            ("claude-opus-5-6", ("4.0", "20.0", "0.20", "5.0")),
            ("claude-opus-5-5", ("4.0", "20.0", "0.20", "5.0")),
            ("claude-sonnet-5-6", ("2.0", "10.0", "0.10", "2.50")),
            ("claude-sonnet-5-5", ("2.0", "10.0", "0.10", "2.50")),
            ("claude-sonnet-5", ("2.0", "10.0", "0.20", "2.50")),
            ("claude-haiku-5-5", ("0.10", "0.50", "0.01", "0.125")),
        ],
    )
    def test_rate_card(self, model: str, rates: tuple[str, str, str, str]) -> None:
        ledger = UsageLedger()
        million = 1_000_000
        ledger.add(
            model,
            ModelTally(
                input_tokens=million,
                output_tokens=million,
                cache_read_tokens=million,
                cache_creation_tokens=million,
            ),
        )
        assert ledger.cost() == sum(Decimal(rate) for rate in rates)


_SERVING_USAGE = {
    "status": "allowed",
    "resetsAt": 1795096800,
    "rateLimitType": "seven_day",
    "utilization": 0.44,
}
_SERVING_LINE = {
    "label": "a",
    "status": "allowed",
    "rate_limit_type": "seven_day",
    "utilization": 0.44,
    "resets_at": 1795096800,
}


def _account_usage_lines(captured: list[Any]) -> list[dict[str, Any]]:
    return [
        {k: v for k, v in entry.items() if k not in ("event", "log_level", "component")}
        for entry in captured
        if entry["event"] == "account_usage"
    ]


class TestAccountUsageLog:
    async def test_run_logs_the_rate_limit_event(self) -> None:
        from printer.support.credentials import Credential, Credentials

        credentials = Credentials(Credential(token="sk-ant-a", label="a"))
        harness = ClaudeAgentSdkHarness(credentials=credentials)

        async def mock_query(prompt: str, options: Any) -> Any:
            yield make_rate_limit_event(**_SERVING_USAGE)
            yield make_result_message(result="done")

        with structlog.testing.capture_logs() as captured, patch_sdk_client(mock_query):
            result = await _run(harness, "test prompt", AsyncMock())

        assert _account_usage_lines(captured) == [_SERVING_LINE]
        assert result.output == "done"

    async def test_complete_logs_the_rate_limit_event(self) -> None:
        from printer.support.credentials import Credential, Credentials

        credentials = Credentials(Credential(token="sk-ant-a", label="a"))
        harness = ClaudeAgentSdkHarness(credentials=credentials)

        async def mock_query(prompt: str, options: Any) -> Any:
            yield make_rate_limit_event(**_SERVING_USAGE)
            yield make_result_message(result="a summary")

        with (
            structlog.testing.capture_logs() as captured,
            patch("claude_agent_sdk.query", side_effect=mock_query),
        ):
            result = await harness.complete("summarize this", spawn=UNCONFINED)

        assert _account_usage_lines(captured) == [_SERVING_LINE]
        assert result.text == "a summary"

    @pytest.mark.parametrize(
        "info",
        [
            pytest.param({}, id="empty"),
            pytest.param({"status": 7, "utilization": "n/a", "resetsAt": {}}, id="wrong-types"),
        ],
    )
    async def test_unexpected_reading_never_breaks_the_run(self, info: dict[str, Any]) -> None:
        async def mock_query(prompt: str, options: Any) -> Any:
            yield make_rate_limit_event(**info)
            yield make_result_message(result="done")

        with structlog.testing.capture_logs() as captured, patch_sdk_client(mock_query):
            result = await _run(ClaudeAgentSdkHarness(), "test prompt", AsyncMock())

        [line] = _account_usage_lines(captured)
        assert line["label"] is None
        assert result.output == "done"


_WEEKLY_REJECTED = {
    "status": "rejected",
    "resetsAt": 1798120800,
    "rateLimitType": "seven_day",
    "utilization": 1.0,
}
_WEEKLY_LIMIT = UsageLimit("seven_day", datetime(2026, 12, 24, 14, tzinfo=UTC))


class TestUsageLimitOnTheAccount:
    """What the CLI said of the limit that refused a run is kept on the account the run
    used, for the operator; a run the account serves clears it."""

    async def test_a_refused_run_keeps_the_limit_and_a_success_clears_it(self) -> None:
        cred = Credential(token="sk-ant-a", label="a")
        harness = ClaudeAgentSdkHarness(credentials=Credentials(cred))

        warned = _SERVING_USAGE | {"status": "allowed_warning"}
        result = await run_capped(harness, "s1", warned, _WEEKLY_REJECTED)

        assert result.is_rate_limited
        assert result.usage_limit == _WEEKLY_LIMIT
        assert (cred.usage_limit, cred.consecutive_caps) == (_WEEKLY_LIMIT, 1)

        assert (await run_served(harness, "s1")).exited_clean
        assert (cred.usage_limit, cred.consecutive_caps) == (None, 0)

    async def test_a_cap_with_no_rejected_reading_keeps_none(self) -> None:
        cred = Credential(token="sk-ant-a", label="a")
        harness = ClaudeAgentSdkHarness(credentials=Credentials(cred))

        assert (await run_capped(harness, "s1", _SERVING_USAGE)).is_rate_limited
        assert (await run_capped(harness, "s2")).usage_limit is None
        assert (cred.usage_limit, cred.consecutive_caps) == (None, 1)

    @pytest.mark.parametrize(
        ("info", "limit"),
        [
            pytest.param(
                {"rateLimitType": "five_hour"}, UsageLimit("five_hour", None), id="no-reset"
            ),
            pytest.param(
                {"resetsAt": 1798120800}, UsageLimit(None, _WEEKLY_LIMIT.resets_at), id="no-name"
            ),
            pytest.param(
                {"rateLimitType": "new_window"}, UsageLimit("new_window", None), id="unknown"
            ),
            pytest.param({"rateLimitType": 7, "resetsAt": "soon"}, None, id="wrong-types"),
            pytest.param({"resetsAt": 10**20}, None, id="out-of-range"),
        ],
    )
    async def test_the_reading_gives_what_it_has_and_never_breaks_the_run(
        self, info: dict[str, Any], limit: UsageLimit | None
    ) -> None:
        cred = Credential(token="sk-ant-a", label="a")
        harness = ClaudeAgentSdkHarness(credentials=Credentials(cred))

        result = await run_capped(harness, "s1", {"status": "rejected", **info})

        assert result.is_rate_limited
        assert cred.usage_limit == limit
        assert cred.consecutive_caps == 1


_FAKE_KEY = "sk-ant-api03-fake-test-key"
_KEY = SecretStr(_FAKE_KEY)


class TestApiKeyAuth:
    """A set API key bills every run: the key is injected, the inherited OAuth
    token is blanked so the two never mix, and the run's cost is marked billed.
    Without a key nothing changes."""

    @pytest.fixture(autouse=True)
    def _inherited_oauth(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # A process that never sealed its environment still holds the token, and the
        # SDK passes os.environ on.
        monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "sk-ant-oat01-inherited")

    def test_a_key_takes_no_credentials(self) -> None:
        from printer.support.credentials import Credential, Credentials

        credentials = Credentials(Credential(token="sk-ant-oat01-signed-in", label="a"))
        with pytest.raises(ValueError, match="no credentials"):
            ClaudeAgentSdkHarness(credentials=credentials, api_key=_KEY)

    async def test_run_bills_the_key(self) -> None:
        harness = ClaudeAgentSdkHarness(api_key=_KEY)
        seen: list[Any] = []

        async def mock_query(prompt: str, options: Any) -> Any:
            seen.append(options)
            yield make_result_message(result="done", total_cost_usd=0.42)

        with patch_sdk_client(mock_query):
            result = await _run(harness, "p", AsyncMock())

        (options,) = seen
        assert options.env["ANTHROPIC_API_KEY"] == _FAKE_KEY
        assert options.env["CLAUDE_CODE_OAUTH_TOKEN"] == ""
        assert result.metadata["cost_usd"] == "0.42"
        assert result.metadata["billed"] == "true"

    async def test_complete_bills_the_key(self) -> None:
        harness = ClaudeAgentSdkHarness(api_key=_KEY)
        seen: list[Any] = []

        async def mock_query(prompt: str, options: Any) -> Any:
            seen.append(options)
            yield make_result_message(result="answer", total_cost_usd=0.01)

        with patch("claude_agent_sdk.query", side_effect=mock_query):
            completion = await harness.complete("q", spawn=UNCONFINED)

        (options,) = seen
        assert options.env["ANTHROPIC_API_KEY"] == _FAKE_KEY
        assert options.env["CLAUDE_CODE_OAUTH_TOKEN"] == ""
        assert completion.metadata["billed"] == "true"

    async def test_subscription_run_carries_no_key_and_no_billed_mark(self) -> None:
        from printer.support.credentials import Credential, Credentials

        harness = ClaudeAgentSdkHarness(
            credentials=Credentials(Credential(token="sk-ant-oat01-signed-in", label="a"))
        )
        seen: list[Any] = []

        async def mock_query(prompt: str, options: Any) -> Any:
            seen.append(options)
            yield make_result_message(result="done", total_cost_usd=0.42)

        with patch_sdk_client(mock_query):
            result = await _run(harness, "p", AsyncMock())

        (options,) = seen
        assert options.env["CLAUDE_CODE_OAUTH_TOKEN"] == "sk-ant-oat01-signed-in"
        assert "ANTHROPIC_API_KEY" not in options.env
        assert "billed" not in result.metadata

    @pytest.mark.parametrize(
        ("cli_error", "error_type"),
        [
            ("rate_limit", "rate_limit"),  # 429 after the CLI's retries
            ("overloaded", "transient"),  # 529
            ("server_error", "transient"),  # other 5xx
            ("authentication_failed", "auth"),  # invalid or revoked key
            ("billing_error", "auth"),  # credit balance too low
        ],
    )
    async def test_key_errors_map_to_the_failure_policy_types(
        self, cli_error: str, error_type: str
    ) -> None:
        """The CLI reports the same error kinds under a key; the existing mapping
        types them, and the orchestrator's policy for a run with no tracked sign-in
        applies."""
        harness = ClaudeAgentSdkHarness(api_key=_KEY)

        async def mock_query(prompt: str, options: Any) -> Any:
            yield _make_assistant_message_with_error(cli_error)
            yield make_result_message(result="", is_error=True, num_turns=1)

        with patch_sdk_client(mock_query):
            result = await _run(harness, "p", AsyncMock())

        assert result.error_type == error_type
        assert harness.credentials is None

    def test_usage_metadata_marks_billed_only_with_a_cost(self) -> None:
        assert _usage_metadata(make_result_message(total_cost_usd=1.0), billed=True) == {
            "cost_usd": "1.0",
            "billed": "true",
        }
        assert _usage_metadata(make_result_message(), billed=True) == {}


# --- Landlock wiring ---------------------------------------------------------------

_REFUSAL_LINE = "landlock: grant path missing: /x; refusing to run unconfined"


async def _refused_query(prompt: str, options: Any) -> Any:
    """The CLI as the shim leaves it when it refuses: its line on stderr, exit 126."""
    from claude_agent_sdk import ProcessError

    options.stderr(_REFUSAL_LINE)
    raise ProcessError("Command failed with exit code 126", exit_code=126)
    yield  # an async generator


class TestLandlockWiring:
    async def test_a_confined_run_starts_the_cli_through_the_shim(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cli = tmp_path / "claude"
        cli.write_text("")
        cli.chmod(0o755)
        monkeypatch.setenv(_CLI_PATH_ENV, str(cli))
        sandbox_layout(tmp_path / "home", monkeypatch)
        spawn = agent_spawn(confined_settings(), AgentRole.AGENT, session_id=SAMPLE_SESSION_ID)
        seen: dict[str, Any] = {}

        async def mock_query(prompt: str, options: Any) -> Any:
            seen["options"] = options
            yield make_result_message(result="done")

        probe = MagicMock(stdout="9.9.9 (Claude Code)\n")
        with (
            patch("printer.harnesses.claude_agent_sdk.subprocess.run", return_value=probe),
            patch_sdk_client(mock_query),
        ):
            await ClaudeAgentSdkHarness().run(
                "p", SAMPLE_MCP, SAMPLE_SESSION_ID, output=AsyncMock(), spawn=spawn
            )

        options = seen["options"]
        assert options.cli_path == str(SHIM)
        assert json.loads(options.env[POLICY_ENV])["exec"] == str(cli)
        assert options.env["HOME"] == spawn.env["HOME"]

    async def test_the_bearer_never_reaches_the_cli_argv(self) -> None:
        """The --mcp-config header names the env var; the CLI expands it from its env."""
        seen: dict[str, Any] = {}

        async def mock_query(prompt: str, options: Any) -> Any:
            seen["options"] = options
            yield make_result_message(result="done")

        with patch_sdk_client(mock_query):
            await _run(ClaudeAgentSdkHarness(), "p", AsyncMock())

        options = seen["options"]
        (server,) = options.mcp_servers.values()
        assert server["headers"] == {"Authorization": "Bearer ${PRINTER_MCP_TOKEN}"}
        assert SAMPLE_MCP.bearer_token not in json.dumps(options.mcp_servers)
        assert options.env["PRINTER_MCP_TOKEN"] == SAMPLE_MCP.bearer_token

    async def test_a_refused_run_carries_the_shims_line_in_its_error(self) -> None:
        with patch_sdk_client(_refused_query):
            result = await _run(ClaudeAgentSdkHarness(), "p", AsyncMock())

        assert _REFUSAL_LINE in result.error.splitlines()

    async def test_a_refused_completion_carries_the_shims_line(self) -> None:
        with (
            patch("claude_agent_sdk.query", side_effect=_refused_query),
            pytest.raises(RuntimeError) as raised,
        ):
            await ClaudeAgentSdkHarness().complete("p", spawn=UNCONFINED)
        assert _REFUSAL_LINE in str(raised.value).splitlines()


class TestUnconfinedReadBlock:
    """From source nothing confines an agent: a restricted run's file tools read only its
    working directory and the directories its spawn names."""

    @staticmethod
    async def _options(spawn: Spawn, tool_access: ToolAccess) -> Any:
        seen: dict[str, Any] = {}

        async def mock_query(prompt: str, options: Any) -> Any:
            seen["options"] = options
            yield make_result_message(result="done")

        with patch_sdk_client(mock_query):
            await ClaudeAgentSdkHarness().run(
                "p", SAMPLE_MCP, SAMPLE_SESSION_ID, output=AsyncMock(), spawn=spawn,
                tool_access=tool_access,
            )  # fmt: skip
        return seen["options"]

    async def test_a_restricted_run_blocks_reads_outside_its_working_directories(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Its spawn's reads become working directories; one that doesn't exist is left out,
        since the CLI refuses to start on it."""
        monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
        roots = (tmp_path / "pkg", tmp_path / "logs")
        for root in roots:
            root.mkdir()
        spawn = Spawn(confined=False, reads=(*roots, tmp_path / "missing"))
        options = await self._options(spawn, ToolAccess.RESTRICTED)
        settings = json.loads(options.settings)
        assert settings["permissions"]["blockReadsOutsideWorkingDirectories"] is True
        assert settings.items() >= SESSION_ISOLATION_SETTINGS.items()
        assert options.add_dirs == [str(root) for root in roots]

    @pytest.mark.parametrize("config_dir", [None, "/opt/my-claude"])
    async def test_the_users_own_config_dir_keeps_only_what_the_run_needs(
        self, monkeypatch: pytest.MonkeyPatch, config_dir: str | None
    ) -> None:
        """On the user's own login the CLI keeps their config dir (``CLAUDE_CONFIG_DIR``
        when set) and would leave its instructions, rules, commands, agents, skills and
        plugins readable under the block: those are denied."""
        if config_dir is None:
            monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
        else:
            monkeypatch.setenv("CLAUDE_CONFIG_DIR", config_dir)
        options = await self._options(Spawn(confined=False), ToolAccess.RESTRICTED)
        root = config_dir or str(Path.home() / ".claude")
        names = ("CLAUDE.md", "rules", "commands", "agents", "skills", "plugins")
        assert json.loads(options.settings)["permissions"]["deny"] == [
            f"Read(/{root}/{name})" for name in names
        ]

    async def test_printers_own_config_dir_is_the_one_denied_on_its_login(self) -> None:
        harness = ClaudeAgentSdkHarness(api_key=SecretStr("sk-ant-test"))
        seen: dict[str, Any] = {}

        async def mock_query(prompt: str, options: Any) -> Any:
            seen["options"] = options
            yield make_result_message(result="done")

        with patch_sdk_client(mock_query):
            await harness.run(
                "p", SAMPLE_MCP, SAMPLE_SESSION_ID, output=AsyncMock(), spawn=UNCONFINED
            )
        deny = json.loads(seen["options"].settings)["permissions"]["deny"]
        assert deny[0] == f"Read(/{paths.AGENT_CLAUDE_HOME / '.claude' / 'CLAUDE.md'})"

    @pytest.mark.parametrize("tool_access", [ToolAccess.UNRESTRICTED, ToolAccess.READ_ONLY])
    async def test_a_run_with_a_shell_reads_as_before(
        self, tool_access: ToolAccess, tmp_path: Path
    ) -> None:
        options = await self._options(Spawn(confined=False, reads=(tmp_path,)), tool_access)
        assert json.loads(options.settings) == SESSION_ISOLATION_SETTINGS
        assert options.add_dirs == []

    @pytest.mark.parametrize("version", ["9.9.9 (Claude Code)", "wrapper"])
    async def test_a_confined_run_reads_as_before(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: str
    ) -> None:
        """In the container Landlock confines the run; its options don't change, and it
        starts on a CLI whatever version it reports."""
        cli = tmp_path / "claude"
        cli.write_text("")
        cli.chmod(0o755)
        monkeypatch.setenv(_CLI_PATH_ENV, str(cli))
        sandbox_layout(tmp_path / "home", monkeypatch)
        spawn = agent_spawn(confined_settings(), AgentRole.AGENT, session_id=SAMPLE_SESSION_ID)
        probe = MagicMock(stdout=f"{version}\n")
        with patch("printer.harnesses.claude_agent_sdk.subprocess.run", return_value=probe):
            options = await self._options(spawn, ToolAccess.RESTRICTED)
        assert json.loads(options.settings) == SESSION_ISOLATION_SETTINGS
        assert options.add_dirs == []
        assert "CLAUDE_CONFIG_DIR" not in options.env
        assert options.hooks is None

    async def test_a_cli_without_the_block_refuses_the_run(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A CLI older than the setting ignores it: the run doesn't start."""
        monkeypatch.setattr(
            "printer.harnesses.claude_agent_sdk.resolve_cli",
            lambda: ResolvedCli(Path("/opt/claude"), "2.1.256 (Claude Code)", "CLAUDE_CLI_PATH"),
        )
        with pytest.raises(RuntimeError, match=r"2\.1\.257"):
            await self._options(Spawn(confined=False), ToolAccess.RESTRICTED)

    @pytest.mark.parametrize(
        "cli",
        [
            ResolvedCli(Path("/opt/claude-wrapper"), "wrapper", "CLAUDE_CLI_PATH"),
            ResolvedCli(None, "", "unbundled"),
        ],
        ids=["unparsed", "unbundled"],
    )
    async def test_a_cli_whose_version_is_unknown_refuses_the_run(
        self, monkeypatch: pytest.MonkeyPatch, cli: ResolvedCli
    ) -> None:
        """It may be one that ignores the setting: the run doesn't start, and says what
        to set."""
        monkeypatch.setattr("printer.harnesses.claude_agent_sdk.resolve_cli", lambda: cli)
        with pytest.raises(RuntimeError, match=rf"can't read.*{_CLI_PATH_ENV}"):
            await self._options(Spawn(confined=False), ToolAccess.RESTRICTED)


class TestUnconfinedClaudeConfig:
    """Unconfined, a run on a login Printer supplies keeps the CLI's config apart from the
    user's own ~/.claude, which the CLI would keep readable to the agent."""

    @staticmethod
    async def _options(harness: ClaudeAgentSdkHarness, spawn: Spawn = UNCONFINED) -> Any:
        seen: dict[str, Any] = {}

        async def mock_query(prompt: str, options: Any) -> Any:
            seen["options"] = options
            yield make_result_message(result="done")

        with patch_sdk_client(mock_query):
            await harness.run("p", SAMPLE_MCP, SAMPLE_SESSION_ID, output=AsyncMock(), spawn=spawn)
        return seen["options"]

    async def test_a_run_on_printers_login_keeps_its_config_in_the_state_dir(self) -> None:
        harness = ClaudeAgentSdkHarness(api_key=SecretStr("sk-ant-test"))
        options = await self._options(harness)
        config = paths.AGENT_CLAUDE_HOME / ".claude"
        assert options.env["CLAUDE_CONFIG_DIR"] == str(config)
        assert config.is_dir()

    async def test_a_completion_on_printers_login_keeps_it_there_too(self) -> None:
        seen: list[Any] = []

        async def mock_query(prompt: str, options: Any) -> Any:
            seen.append(options)
            yield make_result_message(result="done")

        harness = ClaudeAgentSdkHarness(api_key=SecretStr("sk-ant-test"))
        with patch("claude_agent_sdk.query", side_effect=mock_query):
            await harness.complete("p", spawn=UNCONFINED)
        assert seen[0].env["CLAUDE_CONFIG_DIR"] == str(paths.AGENT_CLAUDE_HOME / ".claude")

    async def test_a_run_on_the_users_own_claude_login_keeps_their_config(self) -> None:
        """With no login of Printer's, the CLI signs in from the user's config dir."""
        harness = ClaudeAgentSdkHarness()
        options = await self._options(harness)
        assert "CLAUDE_CONFIG_DIR" not in options.env


class TestContainedSends:
    """From source an agent's SendMessage reaches only what its own run started."""

    @staticmethod
    async def _decide(hooks: dict[str, Any], to: str, **context: str) -> str:
        (send,) = hooks["PreToolUse"][0].hooks
        data = {"hook_event_name": "PreToolUse", "tool_name": "SendMessage"}
        out = await send({**data, "tool_input": {"to": to}, **context}, None, {"signal": None})
        return "allow" if out == {} else out["hookSpecificOutput"]["permissionDecision"]

    async def test_an_unconfined_run_gets_the_send_guard(self, tmp_path: Path) -> None:
        options = await TestUnconfinedReadBlock._options(
            Spawn(confined=False), ToolAccess.UNRESTRICTED
        )
        assert set(options.hooks) == {"SubagentStart", "PreToolUse"}
        (matcher,) = options.hooks["PreToolUse"]
        assert (matcher.matcher, matcher.on_failure) == ("SendMessage", "block")

    async def test_a_send_reaches_a_subagent_the_run_started_and_nothing_else(self) -> None:
        hooks = _contained_sends()
        (start,) = hooks["SubagentStart"][0].hooks
        event = {"hook_event_name": "SubagentStart", "agent_id": "a1", "agent_type": "scout"}
        assert await start(event, None, {"signal": None}) == {}
        assert await self._decide(hooks, "a1") == "allow"
        assert await self._decide(hooks, "main", agent_id="a1") == "allow"
        for to in ("a2", "scout", "main", "uds:/tmp/cc-socks/1.sock", "work-3f [ab12cd]"):
            assert await self._decide(hooks, to) == "deny", to

    async def test_each_run_starts_with_no_subagent(self) -> None:
        first, second = _contained_sends(), _contained_sends()
        (start,) = first["SubagentStart"][0].hooks
        await start({"hook_event_name": "SubagentStart", "agent_id": "a1"}, None, {"signal": None})
        assert await self._decide(second, "a1") == "deny"

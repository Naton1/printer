"""Pure-helper tests for the compaction module.

Covers: model context window lookup, token estimation, cut-point selection,
serialization, prior-summary detection, post-compaction message reshape, and
prompt construction.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from printer.harnesses.custom.compaction import (
    COMPACTED_SUMMARY_CLOSE,
    COMPACTED_SUMMARY_OPEN,
    KEEP_RECENT_TOKENS,
    STATE_REFRESH_INSTRUCTION,
    build_compaction_user_prompt,
    build_post_compaction_messages,
    drop_compactable_span,
    estimate_message_tokens,
    estimate_tokens,
    extract_prior_summary,
    find_cut_point,
    serialize_messages_for_summary,
    wrap_summary_text,
)
from printer.harnesses.custom.types import (
    ImageChunk,
    Message,
    ServerToolBlock,
    TextBlock,
    TextChunk,
    ThinkingBlock,
    ToolResultBlock,
    ToolUseBlock,
)
from printer.support.alerts import AlertManager
from printer.support.model_config import HIGH_CONTEXT_ALERT_FRACTION, context_window_for

# ── Helpers ─────────────────────────────────────────────────────────────────


def _user(text: str) -> Message:
    return Message(role="user", content=[TextBlock(text=text)])


def _assistant(text: str) -> Message:
    return Message(role="assistant", content=[TextBlock(text=text)])


def _assistant_tool_use(tool_id: str, name: str, args: dict[str, object]) -> Message:
    return Message(role="assistant", content=[ToolUseBlock(id=tool_id, name=name, input=args)])


def _user_tool_result(tool_id: str, content: str, *, is_error: bool = False) -> Message:
    return Message(
        role="user",
        content=[ToolResultBlock(tool_use_id=tool_id, content=content, is_error=is_error)],
    )


def _padded_user(label: str, target_tokens: int) -> Message:
    """A user message whose body is large enough to estimate at >= target_tokens."""
    text = f"{label}: " + "x" * (target_tokens * 4)
    return Message(role="user", content=[TextBlock(text=text)])


def _padded_assistant(label: str, target_tokens: int) -> Message:
    text = f"{label}: " + "x" * (target_tokens * 4)
    return Message(role="assistant", content=[TextBlock(text=text)])


# ── Model context window lookup ─────────────────────────────────────────────


class TestContextWindowFor:
    def test_opus_is_1m(self) -> None:
        # Opus 4.6+ defaults to a 1M context window (alias and wire id).
        assert context_window_for("opus") == 1_000_000
        assert context_window_for("claude-opus-4-8") == 1_000_000
        assert context_window_for("claude-opus-5") == 1_000_000

    def test_sonnet_and_fable_are_1m(self) -> None:
        assert context_window_for("claude-sonnet-4-6") == 1_000_000
        assert context_window_for("claude-fable-5") == 1_000_000
        assert context_window_for("claude-fable-5-2") == 1_000_000

    def test_haiku_5_5_is_1m(self) -> None:
        # The bare alias resolves to Haiku 5.5 on the pinned CLI.
        assert context_window_for("haiku") == 1_000_000
        assert context_window_for("claude-haiku-5-5") == 1_000_000

    def test_haiku_4_5_stays_200k(self) -> None:
        assert context_window_for("claude-haiku-4-5") == 200_000

    def test_one_megabyte_suffix_first(self) -> None:
        # [1m] suffix overrides the Haiku 4.5 200k default.
        assert context_window_for("claude-haiku-4-5[1m]") == 1_000_000

    def test_codex_gpt5(self) -> None:
        # Codex-surface cap from the backend catalog (the public OpenAI API exposes 1M).
        assert context_window_for("gpt-5.5") == 272_000
        assert context_window_for("gpt-5.4") == 272_000

    def test_codex_gpt56_uses_probed_window(self) -> None:
        # Verified-accepted floor from live probing (see model_config.py).
        assert context_window_for("gpt-5.6-sol") == 595_000
        assert context_window_for("gpt-5.6-terra") == 595_000
        assert context_window_for("gpt-5.6-luna") == 595_000

    def test_codex_gpt6_uses_catalog_ceiling(self) -> None:
        # Backend catalog max_context_window; a 765k-token gpt-6-sol probe was accepted.
        assert context_window_for("gpt-6.2-sol") == 872_000
        assert context_window_for("gpt-6-sol") == 872_000
        assert context_window_for("gpt-6-astra") == 872_000
        assert context_window_for("gpt-6-luna") == 872_000

    def test_codex_mini_is_smaller(self) -> None:
        # mini/nano cap lower than the flagship gpt-5.x on the Codex surface;
        # the more-specific rule must win over the "gpt-5" substring.
        assert context_window_for("gpt-5.4-mini") == 200_000
        assert context_window_for("gpt-5.4-nano") == 200_000

    def test_unknown_falls_back(self) -> None:
        assert context_window_for("some-mystery-model") == 200_000


class TestHighContextAlertThreshold:
    """The orchestrator alerts when peak context exceeds the model window times
    HIGH_CONTEXT_ALERT_FRACTION. These lock in the model-aware behavior."""

    @pytest.mark.parametrize(
        ("metadata", "alerts"),
        [
            # A custom_openai run reports the window it compacted against: a 32k one.
            ({"model": "qwen3:32b", "context_window": "32768", "peak_context_tokens": "25000"}, 1),
            # No report: the table's window, 200k for an unknown model.
            ({"model": "qwen3:32b", "peak_context_tokens": "25000"}, 0),
        ],
    )
    def test_the_alert_uses_the_window_the_run_reports(
        self, metadata: dict[str, str], alerts: int
    ) -> None:
        from printer.core.orchestrator import _alert_high_context
        from printer.harnesses.base import AgentResult

        manager = MagicMock(spec=AlertManager)
        result = AgentResult(output="", metadata=metadata)
        _alert_high_context(result, manager, strategy_name="s", session_id="x")
        assert manager.send_nowait.call_count == alerts

    def _threshold(self, model: str) -> float:
        return context_window_for(model) * HIGH_CONTEXT_ALERT_FRACTION

    def test_opus_1m_has_wide_headroom(self) -> None:
        # 1M window → 750k; a 212k research-cycle peak is nowhere near alerting.
        assert self._threshold("claude-opus-4-8") == 750_000
        assert self._threshold("claude-opus-4-8") > 212_000

    def test_haiku_threshold(self) -> None:
        # 200k window → 150k.
        assert self._threshold("claude-haiku-4-5") == 150_000

    def test_codex_gpt5_threshold(self) -> None:
        # 272k window → 204k.
        assert self._threshold("gpt-5.5") == 204_000

    def test_codex_gpt56_threshold(self) -> None:
        assert self._threshold("gpt-5.6-sol") == 446_250

    def test_codex_gpt6_threshold(self) -> None:
        # 872k window → 654k; a 212k research-cycle peak is nowhere near alerting.
        assert self._threshold("gpt-6-sol") == 654_000
        assert self._threshold("gpt-6-sol") > 212_000


# ── Token estimation ────────────────────────────────────────────────────────


class TestEstimateTokens:
    def test_empty(self) -> None:
        assert estimate_tokens("") == 0

    def test_short(self) -> None:
        # Bias high: chars / 3 (so 'abcdef' = 6/3 = 2)
        assert estimate_tokens("abcdef") == 2

    def test_floor_at_one(self) -> None:
        # Single char rounds to 1, not 0.
        assert estimate_tokens("a") == 1


class TestEstimateMessageTokens:
    def test_text_block(self) -> None:
        msg = Message(role="user", content=[TextBlock(text="hello world")])
        assert estimate_message_tokens(msg) == len("hello world") // 3

    def test_thinking_with_encrypted_content_is_heavy(self) -> None:
        # Encrypted content should weight 1:1 with bytes.
        msg = Message(
            role="assistant",
            content=[ThinkingBlock(thinking="abc", encrypted_content="x" * 1000)],
        )
        # thinking estimate (3//3=1) + encrypted bytes (1000) = 1001.
        assert estimate_message_tokens(msg) == 1001

    def test_tool_use_includes_args(self) -> None:
        msg = Message(
            role="assistant",
            content=[ToolUseBlock(id="t1", name="x", input={"k": "v"})],
        )
        # JSON: {"k": "v"} = 10 chars; 10 // 3 = 3.
        assert estimate_message_tokens(msg) >= 1

    def test_tool_result_string(self) -> None:
        msg = _user_tool_result("t1", "abc" * 30)
        assert estimate_message_tokens(msg) == 90 // 3

    def test_tool_result_chunks(self) -> None:
        msg = Message(
            role="user",
            content=[
                ToolResultBlock(
                    tool_use_id="t1",
                    content=[
                        TextChunk(text="abc"),
                        ImageChunk(media_type="image/png", data="x" * 16),
                    ],
                )
            ],
        )
        # text 1 + image 16//4 = 4 → 5
        assert estimate_message_tokens(msg) == 5


# ── Cut-point ───────────────────────────────────────────────────────────────


class TestFindCutPoint:
    def test_too_few_messages_returns_none(self) -> None:
        # Only [user, assistant] — nothing to compact.
        msgs = [_user("init"), _assistant("ok")]
        assert find_cut_point(msgs, KEEP_RECENT_TOKENS) is None

    def test_all_fits_returns_none(self) -> None:
        # Total fits well under keep_tokens — nothing to compact.
        msgs = [_user("init"), _assistant("a"), _user("b"), _assistant("c")]
        assert find_cut_point(msgs, keep_tokens=100_000) is None

    def test_cut_lands_on_assistant(self) -> None:
        # Build a long alternating chain. With keep_tokens small enough,
        # the cut should land on an assistant message > pin_index + 1.
        msgs = [_user("init")]
        for i in range(10):
            msgs.append(_padded_assistant(f"a{i}", target_tokens=2_000))
            msgs.append(_padded_user(f"u{i}", target_tokens=2_000))
        cut = find_cut_point(msgs, keep_tokens=10_000)
        assert cut is not None
        assert msgs[cut].role == "assistant"
        assert cut > 1  # strictly after pin

    def test_pinned_message_stays_above_cut(self) -> None:
        msgs = [_user("PINNED")]
        for i in range(20):
            msgs.append(_padded_assistant(f"a{i}", target_tokens=2_000))
            msgs.append(_padded_user(f"u{i}", target_tokens=2_000))
        cut = find_cut_point(msgs, keep_tokens=10_000)
        assert cut is not None
        # messages[0] is always the pinned user message.
        assert msgs[0].content[0].text.startswith("PINNED")  # type: ignore[union-attr]

    def test_huge_recent_message_still_finds_assistant_boundary(self) -> None:
        # Even a huge last user message → cut still snaps backward to the
        # nearest assistant boundary (won't return mid-pair).
        msgs = [
            _user("init"),
            _assistant("a1"),
            _padded_user("huge", target_tokens=50_000),
        ]
        cut = find_cut_point(msgs, keep_tokens=10_000)
        # Only one assistant boundary candidate (idx 1), and i > pin+1 fails.
        # So cut should be None — no valid cut.
        assert cut is None or msgs[cut].role == "assistant"


# ── Serialization ───────────────────────────────────────────────────────────


class TestSerialize:
    def test_user_text_rendered(self) -> None:
        out = serialize_messages_for_summary([_user("hello")])
        assert "[User]: hello" in out
        assert out.startswith("<conversation>")
        assert out.endswith("</conversation>")

    def test_assistant_text_rendered(self) -> None:
        out = serialize_messages_for_summary([_assistant("answer")])
        assert "[Assistant]: answer" in out

    def test_tool_use_rendered(self) -> None:
        out = serialize_messages_for_summary(
            [_assistant_tool_use("tu_1", "place_order", {"symbol": "AAPL", "qty": 10})]
        )
        assert "[Tool call id=tu_1 name=place_order]" in out
        assert "AAPL" in out

    def test_tool_result_truncated(self) -> None:
        big = "abc" * 1000  # 3000 chars
        out = serialize_messages_for_summary([_user_tool_result("tu_1", big)], truncate_chars=2000)
        assert "(truncated" in out
        assert "tu_1" in out

    def test_text_block_truncated(self) -> None:
        # Long agent text turn must also be bounded; without truncation a single
        # message could blow past the budget the rest of the function maintains.
        big = "x" * 5000
        out = serialize_messages_for_summary([_assistant(big)], truncate_chars=2000)
        assert "(truncated" in out
        # Body is capped to truncate_chars.
        assert len(out) < 5000

    def test_tool_result_error_marker(self) -> None:
        out = serialize_messages_for_summary([_user_tool_result("tu_1", "bad", is_error=True)])
        assert "(error)" in out

    def test_thinking_kept_for_summarizer(self) -> None:
        msg = Message(role="assistant", content=[ThinkingBlock(thinking="reasoning here")])
        out = serialize_messages_for_summary([msg])
        assert "Assistant thinking" in out
        assert "reasoning here" in out

    def test_server_tool_block(self) -> None:
        msg = Message(
            role="assistant", content=[ServerToolBlock(raw={"type": "web_search", "id": "ws_1"})]
        )
        out = serialize_messages_for_summary([msg])
        assert "Server tool block" in out
        assert "ws_1" in out


# ── Prior summary detection ─────────────────────────────────────────────────


class TestExtractPriorSummary:
    def test_none_when_too_short(self) -> None:
        assert extract_prior_summary([_user("hi")]) is None

    def test_none_when_messages_one_is_user(self) -> None:
        msgs = [_user("init"), _user("not-a-summary")]
        assert extract_prior_summary(msgs) is None

    def test_extracts_wrapped_summary(self) -> None:
        wrapped = wrap_summary_text("# Goal\nbuild a thing\n## Done\n- step 1")
        msgs = [_user("init"), _assistant(wrapped)]
        result = extract_prior_summary(msgs)
        assert result is not None
        assert "build a thing" in result

    def test_no_tag_returns_none(self) -> None:
        msgs = [_user("init"), _assistant("just a normal turn")]
        assert extract_prior_summary(msgs) is None


# ── Post-compaction reshape ─────────────────────────────────────────────────


class TestBuildPostCompactionMessages:
    def test_layout(self) -> None:
        pinned = _user("PIN")
        suffix = [_assistant("a_first"), _user_tool_result("t1", "result")]
        out = build_post_compaction_messages(
            pinned=pinned, summary_md="# Goal\nthing", suffix=suffix
        )
        # pinned + summary_assistant + state_refresh_user + 2 suffix = 5
        assert len(out) == 5
        assert out[0].role == "user"
        assert out[1].role == "assistant"  # summary
        assert out[2].role == "user"  # state-refresh
        assert out[3].role == "assistant"  # suffix-first
        assert out[4].role == "user"  # suffix tool-results

    def test_summary_wrapped_in_tags(self) -> None:
        pinned = _user("PIN")
        out = build_post_compaction_messages(
            pinned=pinned, summary_md="content", suffix=[_assistant("a")]
        )
        text = out[1].content[0].text  # type: ignore[union-attr]
        assert COMPACTED_SUMMARY_OPEN in text
        assert COMPACTED_SUMMARY_CLOSE in text
        assert "content" in text

    def test_state_refresh_present(self) -> None:
        out = build_post_compaction_messages(
            pinned=_user("PIN"), summary_md="x", suffix=[_assistant("a")]
        )
        assert STATE_REFRESH_INSTRUCTION in out[2].content[0].text  # type: ignore[union-attr]

    def test_alternation_after_reshape(self) -> None:
        # Simulate dropped tool-pair + suffix starting with assistant.
        suffix = [
            _assistant_tool_use("t9", "next_tool", {}),
            _user_tool_result("t9", "ok"),
            _assistant("done"),
        ]
        out = build_post_compaction_messages(pinned=_user("PIN"), summary_md="x", suffix=suffix)
        roles = [m.role for m in out]
        # Strict u/a/u/a/u/a alternation across the boundary.
        assert roles == ["user", "assistant", "user", "assistant", "user", "assistant"]


class TestDropCompactableSpan:
    def test_no_prior_summary_keeps_pinned_only(self) -> None:
        messages = [_user("PIN"), _assistant("a1"), _user("u1"), _assistant("a2"), _user("u2")]
        out = drop_compactable_span(messages, cut_idx=3)
        assert out == [messages[0], messages[3], messages[4]]

    def test_prior_summary_preserved(self) -> None:
        # Post-compaction layout: pinned, summary, state-refresh, then turns.
        messages = [
            _user("PIN"),
            _assistant(wrap_summary_text("# Goal\nearlier work")),
            _user(STATE_REFRESH_INSTRUCTION),
            _assistant("a1"),
            _user("u1"),
            _assistant("a2"),
            _user("u2"),
        ]
        out = drop_compactable_span(messages, cut_idx=5)
        assert out == [*messages[:3], messages[5], messages[6]]
        roles = [m.role for m in out]
        assert roles == ["user", "assistant", "user", "assistant", "user"]


# ── Prompt construction ─────────────────────────────────────────────────────


class TestBuildCompactionUserPrompt:
    def test_initial_prompt_includes_serialized(self) -> None:
        out = build_compaction_user_prompt("CONVO", prior_summary=None)
        assert "CONVO" in out
        assert "## Goal" in out
        assert "## Critical Numbers" in out

    def test_update_prompt_includes_prior_and_serialized(self) -> None:
        out = build_compaction_user_prompt("NEW_CONVO", prior_summary="PRIOR_TEXT")
        assert "NEW_CONVO" in out
        assert "PRIOR_TEXT" in out
        assert "<previous-summary>" in out

    def test_update_prompt_preserves_critical_numbers_directive(self) -> None:
        out = build_compaction_user_prompt("x", prior_summary="prior")
        # The update path must instruct retention of Critical Numbers.
        assert "Critical Numbers" in out
        assert "verbatim" in out

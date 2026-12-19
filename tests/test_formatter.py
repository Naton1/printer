"""Tests for the dashboard output formatter."""

from printer.dashboard.output_formatter import OutputFormatter, format_events
from printer.tracking.models import EventBlock, EventType


def _block(event_type: str, content: str, **kwargs: object) -> EventBlock:
    """Helper to build an EventBlock with defaults."""
    return EventBlock(
        seq=kwargs.get("seq", 0),  # type: ignore[typeddict-item]
        event_type=event_type,
        timestamp=str(kwargs.get("timestamp", "")),
        content=content,
        tool_name=kwargs.get("tool_name"),  # type: ignore[typeddict-item]
        tool_call_id=kwargs.get("tool_call_id"),  # type: ignore[typeddict-item]
        parent_tool_use_id=kwargs.get("parent_tool_use_id"),  # type: ignore[typeddict-item]
    )


class TestOutputFormatter:
    """Unit tests for the stateful OutputFormatter (static mode)."""

    def test_plain_text(self) -> None:
        fmt = OutputFormatter()
        html = fmt.format_event(EventType.TEXT, "Hello world") + fmt.close()
        assert "Hello world" in html
        assert "out-text" in html

    def test_thinking_block(self) -> None:
        fmt = OutputFormatter()
        html = fmt.format_event(EventType.THINKING, "I should check the market") + fmt.close()
        assert "out-thinking" in html
        assert "Thinking" in html
        assert "I should check the market" in html

    def test_tool_call_block(self) -> None:
        fmt = OutputFormatter()
        html = (
            fmt.format_event(EventType.TOOL_CALL, '{"symbol": "SPY"}', tool_name="get_positions")
            + fmt.close()
        )
        assert "out-tool" in html
        assert "get_positions" in html
        assert "&quot;symbol&quot;" in html

    def test_tool_result_block(self) -> None:
        fmt = OutputFormatter()
        html = fmt.format_event(EventType.TOOL_RESULT, '{"status": "open"}') + fmt.close()
        assert "out-result" in html
        assert "status" in html

    def test_tool_error_block(self) -> None:
        fmt = OutputFormatter()
        html = fmt.format_event(EventType.TOOL_ERROR, "Connection refused") + fmt.close()
        assert "out-error" in html
        assert "Connection refused" in html

    def test_cycle_error_block(self) -> None:
        fmt = OutputFormatter()
        html = (
            fmt.format_event(
                EventType.ERROR, "Command failed with exit code 1", timestamp="17:59:54"
            )
            + fmt.close()
        )
        assert "out-cycle-error" in html
        assert "Command failed with exit code 1" in html
        assert "17:59:54" in html

    def test_section_transitions(self) -> None:
        fmt = OutputFormatter()
        html = ""
        html += fmt.format_event(EventType.THINKING, "Let me check...")
        html += fmt.format_event(EventType.TOOL_CALL, "{}", tool_name="get_trading_clock")
        html += fmt.format_event(EventType.TOOL_RESULT, "open")
        html += fmt.format_event(EventType.THINKING, "Market is open.\nI should place a trade.")
        html += fmt.close()
        assert "out-thinking" in html
        assert "out-tool" in html
        assert "out-result" in html
        assert "Market is open." in html
        assert "I should place a trade." in html

    def test_multiple_thinking_blocks(self) -> None:
        fmt = OutputFormatter()
        html = ""
        html += fmt.format_event(EventType.THINKING, "First thought", new_block=True)
        html += fmt.format_event(EventType.THINKING, "Second thought", new_block=True)
        html += fmt.close()
        assert html.count("out-thinking") >= 2
        assert "First thought" in html
        assert "Second thought" in html

    def test_html_escaping(self) -> None:
        fmt = OutputFormatter()
        html = fmt.format_event(EventType.THINKING, "<script>alert('xss')</script>") + fmt.close()
        assert "<script>" not in html
        assert "&lt;script&gt;" in html

    def test_close_without_open(self) -> None:
        fmt = OutputFormatter()
        assert fmt.close() == ""

    def test_tool_name_escaping(self) -> None:
        fmt = OutputFormatter()
        html = fmt.format_event(EventType.TOOL_CALL, "args", tool_name="<dangerous>") + fmt.close()
        assert "&lt;dangerous&gt;" in html
        assert "<dangerous>" not in html

    def test_thinking_with_timestamp(self) -> None:
        fmt = OutputFormatter()
        html = (
            fmt.format_event(EventType.THINKING, "I should check the market", timestamp="14:23:05")
            + fmt.close()
        )
        assert "out-thinking" in html
        assert "14:23:05" in html
        assert "out-ts" in html

    def test_tool_call_with_timestamp(self) -> None:
        fmt = OutputFormatter()
        html = (
            fmt.format_event(
                EventType.TOOL_CALL,
                '{"symbol": "SPY"}',
                tool_name="get_positions",
                timestamp="14:23:07",
            )
            + fmt.close()
        )
        assert "out-tool" in html
        assert "get_positions" in html
        assert "14:23:07" in html
        assert "out-ts" in html

    def test_result_with_tool_name(self) -> None:
        fmt = OutputFormatter()
        html = (
            fmt.format_event(
                EventType.TOOL_RESULT, "result data", tool_name="get_quote", timestamp="14:25:10"
            )
            + fmt.close()
        )
        assert "out-result" in html
        assert "out-result-label" in html
        assert "get_quote" in html
        assert "14:25:10" in html

    def test_error_with_tool_name(self) -> None:
        fmt = OutputFormatter()
        html = (
            fmt.format_event(
                EventType.TOOL_ERROR, "timeout", tool_name="place_order", timestamp="14:26:00"
            )
            + fmt.close()
        )
        assert "out-error" in html
        assert "out-error-label" in html
        assert "place_order" in html
        assert "14:26:00" in html

    def test_subagent_header_emitted(self) -> None:
        """Subagent attribution marker should be emitted when parent_tool_use_id appears."""
        fmt = OutputFormatter()
        # First emit a tool_call block to populate _subagent_names
        html = fmt.format_event(
            EventType.TOOL_CALL,
            '{"symbol": "AAPL"}',
            tool_name="market_researcher",
            tool_call_id="tu-abc123",
        )
        # Then emit an event with matching parent_tool_use_id
        html += fmt.format_event(
            EventType.TEXT,
            "Market data: AAPL is up 2%",
            parent_tool_use_id="tu-abc123",
        )
        html += fmt.close()

        # Should contain the subagent header marker with the resolved name
        assert "out-subagent-header" in html
        assert "market_researcher" in html or "market" in html
        assert "▶" in html

    def test_return_to_main_marker(self) -> None:
        """Returning to main agent (parent_tool_use_id=None) should emit return marker."""
        fmt = OutputFormatter()
        # Start with a subagent block
        html = fmt.format_event(
            EventType.TOOL_CALL,
            '{"symbol": "AAPL"}',
            tool_name="researcher",
            tool_call_id="tu-1",
        )
        html += fmt.format_event(
            EventType.TEXT,
            "Research complete",
            parent_tool_use_id="tu-1",
        )
        # Return to main agent
        html += fmt.format_event(
            EventType.TEXT,
            "Now executing trade",
        )
        html += fmt.close()

        # Should contain the return-to-main marker
        assert "◀" in html

    def test_unknown_subagent_uses_generic_label(self) -> None:
        """A nested subagent with no recorded spawn gets a generic label, never the raw id."""
        fmt = OutputFormatter()
        # A text event whose parent_tool_use_id has no preceding tool_call (a deeply
        # nested subagent the harness never recorded a name for).
        raw_id = "toolu_016fUBL9okzzrAmWD6kNFo5P"
        html = fmt.format_event(
            EventType.TEXT,
            "Output from unknown subagent",
            parent_tool_use_id=raw_id,
        )
        html += fmt.close()

        # Generic "subagent" label with a short id suffix to disambiguate — and the
        # raw toolu_ id must never leak into the UI.
        assert "subagent" in html
        assert "Fo5P" in html
        assert raw_id not in html


class TestStreamingFormatter:
    """Tests for the streaming mode OutputFormatter (flat divs)."""

    def test_no_details_elements(self) -> None:
        fmt = OutputFormatter(streaming=True)
        html = ""
        html += fmt.format_event(EventType.THINKING, "Let me check...")
        html += fmt.format_event(EventType.TOOL_CALL, "{}", tool_name="get_trading_clock")
        html += fmt.format_event(EventType.TOOL_RESULT, "open")
        html += fmt.close()
        assert "<details" not in html
        assert "<pre" not in html

    def test_self_contained_divs(self) -> None:
        fmt = OutputFormatter(streaming=True)
        chunks = [
            fmt.format_event(EventType.THINKING, ""),
            fmt.format_event(EventType.THINKING, "Some thinking"),
            fmt.format_event(EventType.TOOL_CALL, "args", tool_name="foo"),
            fmt.close(),
        ]
        for chunk in chunks:
            if not chunk:
                continue
            assert chunk.count("<div") == chunk.count("</div>")

    def test_thinking_marker_and_chunk(self) -> None:
        fmt = OutputFormatter(streaming=True)
        html = fmt.format_event(EventType.THINKING, "I should check the market") + fmt.close()
        assert "out-marker-thinking" in html
        assert "Thinking" in html
        assert "out-chunk-thinking" in html
        assert "I should check the market" in html

    def test_tool_call_marker_and_chunk(self) -> None:
        fmt = OutputFormatter(streaming=True)
        html = (
            fmt.format_event(EventType.TOOL_CALL, '{"symbol": "SPY"}', tool_name="get_positions")
            + fmt.close()
        )
        assert "out-marker-tool" in html
        assert "get_positions" in html
        assert "out-chunk-tool" in html
        assert "&quot;symbol&quot;" in html

    def test_tool_result_chunk(self) -> None:
        fmt = OutputFormatter(streaming=True)
        html = fmt.format_event(EventType.TOOL_RESULT, '{"status": "open"}') + fmt.close()
        assert "out-chunk-result" in html
        assert "status" in html

    def test_tool_error_chunk(self) -> None:
        fmt = OutputFormatter(streaming=True)
        html = fmt.format_event(EventType.TOOL_ERROR, "Connection refused") + fmt.close()
        assert "out-chunk-error" in html
        assert "Connection refused" in html

    def test_plain_text_chunk(self) -> None:
        fmt = OutputFormatter(streaming=True)
        html = fmt.format_event(EventType.TEXT, "Hello world") + fmt.close()
        assert "out-chunk-plain" in html
        assert "Hello world" in html

    def test_html_escaping(self) -> None:
        fmt = OutputFormatter(streaming=True)
        html = fmt.format_event(EventType.THINKING, "<script>alert('xss')</script>") + fmt.close()
        assert "<script>" not in html
        assert "&lt;script&gt;" in html

    def test_close_is_noop(self) -> None:
        fmt = OutputFormatter(streaming=True)
        fmt.format_event(EventType.THINKING, "some text")
        closing = fmt.close()
        assert "</details>" not in closing
        assert "</pre>" not in closing

    def test_whitespace_only_skipped(self) -> None:
        fmt = OutputFormatter(streaming=True)
        html = fmt.format_event(EventType.TEXT, "   \n  ")
        assert html == ""

    def test_streaming_thinking_with_timestamp(self) -> None:
        fmt = OutputFormatter(streaming=True)
        html = (
            fmt.format_event(EventType.THINKING, "Market check", timestamp="09:15:30") + fmt.close()
        )
        assert "out-marker-thinking" in html
        assert "09:15:30" in html
        assert "out-ts" in html

    def test_streaming_tool_with_timestamp(self) -> None:
        fmt = OutputFormatter(streaming=True)
        html = (
            fmt.format_event(
                EventType.TOOL_CALL, "args", tool_name="get_portfolio", timestamp="09:15:32"
            )
            + fmt.close()
        )
        assert "out-marker-tool" in html
        assert "get_portfolio" in html
        assert "09:15:32" in html
        assert "out-ts" in html

    def test_streaming_result_with_name(self) -> None:
        fmt = OutputFormatter(streaming=True)
        html = (
            fmt.format_event(
                EventType.TOOL_RESULT, "result data", tool_name="get_quote", timestamp="14:25:10"
            )
            + fmt.close()
        )
        assert "out-marker-result" in html
        assert "get_quote" in html
        assert "14:25:10" in html
        assert "out-ts" in html

    def test_streaming_error_with_name(self) -> None:
        fmt = OutputFormatter(streaming=True)
        html = (
            fmt.format_event(
                EventType.TOOL_ERROR, "timeout", tool_name="place_order", timestamp="14:26:00"
            )
            + fmt.close()
        )
        assert "out-marker-error" in html
        assert "place_order" in html
        assert "timeout" in html

    def test_cycle_error_marker_and_chunk(self) -> None:
        fmt = OutputFormatter(streaming=True)
        html = (
            fmt.format_event(EventType.ERROR, "Agent SDK error: exit code 1", timestamp="17:59:54")
            + fmt.close()
        )
        assert "out-marker-cycle-error" in html
        assert "Error" in html
        assert "out-chunk-cycle-error" in html
        assert "Agent SDK error: exit code 1" in html

    def test_full_cycle_streaming(self) -> None:
        fmt = OutputFormatter(streaming=True)
        html = ""
        html += fmt.format_event(EventType.THINKING, "Let me check the market.")
        html += fmt.format_event(
            EventType.TOOL_CALL, '{"symbol": "SPY"}', tool_name="get_trading_clock"
        )
        html += fmt.format_event(EventType.TOOL_RESULT, '{"status": "open"}')
        html += fmt.format_event(EventType.THINKING, "Market is open.\nTime to act.")
        html += fmt.close()
        assert "out-marker-thinking" in html
        assert "out-marker-tool" in html
        assert "out-chunk-thinking" in html
        assert "out-chunk-tool" in html
        assert "out-chunk-result" in html
        assert "get_trading_clock" in html
        assert "Market is open." in html

    def test_consecutive_same_type_no_duplicate_markers(self) -> None:
        """Consecutive same-type events (back-to-back THINKING rows from the
        DB) should NOT produce duplicate section markers."""
        fmt = OutputFormatter(streaming=True)
        html = ""
        html += fmt.format_event(EventType.THINKING, "First chunk of thinking.")
        html += fmt.format_event(EventType.THINKING, "Second chunk, same block.")
        html += fmt.close()
        # Only one "Thinking" marker, but both chunks rendered
        assert html.count("out-marker-thinking") == 1
        assert "First chunk" in html
        assert "Second chunk" in html

    def test_parallel_tool_calls_get_distinct_markers(self) -> None:
        """Back-to-back tool calls with different ids each get their own marker."""
        fmt = OutputFormatter(streaming=True)
        html = ""
        html += fmt.format_event(
            EventType.TOOL_CALL, "{}", tool_name="get_quote", tool_call_id="a1"
        )
        html += fmt.format_event(EventType.TOOL_CALL, "{}", tool_name="get_news", tool_call_id="b2")
        html += fmt.format_event(EventType.TOOL_CALL, "{}", tool_name="get_bars", tool_call_id="c3")
        html += fmt.close()
        assert html.count("out-marker-tool") == 3
        assert "get_quote" in html
        assert "get_news" in html
        assert "get_bars" in html

    def test_parallel_results_attributed_to_correct_tool(self) -> None:
        """A run of results from different tools must NOT collapse under the
        first tool's marker — each result gets its own correctly-named marker."""
        fmt = OutputFormatter(streaming=True)
        html = ""
        html += fmt.format_event(
            EventType.TOOL_RESULT, "QUOTES", tool_name="get_quote", tool_call_id="a1"
        )
        html += fmt.format_event(
            EventType.TOOL_RESULT, "NEWS", tool_name="get_news", tool_call_id="b2"
        )
        html += fmt.format_event(
            EventType.TOOL_ERROR, "BOOM", tool_name="get_bars", tool_call_id="c3"
        )
        html += fmt.close()
        assert html.count("out-marker-result") == 2
        assert html.count("out-marker-error") == 1
        # The news result must appear after the news marker, not under get_quote
        assert html.index("get_news") < html.index("NEWS")
        assert html.index("get_quote") < html.index("QUOTES") < html.index("get_news")

    def test_same_tool_call_id_no_extra_marker(self) -> None:
        """Consecutive chunks sharing one tool_call_id stay under one marker."""
        fmt = OutputFormatter(streaming=True)
        html = ""
        html += fmt.format_event(EventType.TOOL_CALL, "part1 ", tool_name="x", tool_call_id="same")
        html += fmt.format_event(EventType.TOOL_CALL, "part2", tool_name="x", tool_call_id="same")
        html += fmt.close()
        assert html.count("out-marker-tool") == 1

    def test_subagent_marker_div(self) -> None:
        """Streaming mode should emit out-marker-subagent div on attribution change."""
        fmt = OutputFormatter(streaming=True)
        # First emit a tool_call to populate subagent names
        html = fmt.format_event(
            EventType.TOOL_CALL,
            '{"data": "request"}',
            tool_name="analyzer",
            tool_call_id="tu-abc",
        )
        # Then emit an event with parent_tool_use_id
        html += fmt.format_event(
            EventType.TEXT,
            "Analysis: found pattern",
            parent_tool_use_id="tu-abc",
        )
        html += fmt.close()

        # Should contain the subagent marker div
        assert "out-marker-subagent" in html
        assert "analyzer" in html or "▶" in html

    def test_main_marker_div(self) -> None:
        """Streaming mode should emit out-marker-main div when returning to main agent."""
        fmt = OutputFormatter(streaming=True)
        # Start with subagent context
        html = fmt.format_event(
            EventType.TOOL_CALL,
            '{"query": "data"}',
            tool_name="fetcher",
            tool_call_id="tu-1",
        )
        html += fmt.format_event(
            EventType.TEXT,
            "Data fetched",
            parent_tool_use_id="tu-1",
        )
        # Return to main
        html += fmt.format_event(
            EventType.TEXT,
            "Processing complete",
        )
        html += fmt.close()

        # Should contain the main marker div
        assert "out-marker-main" in html


class TestFormatEvents:
    """Tests for format_events (list of typed event dicts)."""

    def test_full_cycle(self) -> None:
        events = [
            _block("thinking", "Let me check."),
            _block("tool_call", '{"symbol": "SPY"}', tool_name="get_clock"),
            _block("tool_result", '{"status": "open"}'),
            _block("thinking", "Market is open."),
        ]
        html = format_events(events)
        assert "out-thinking" in html
        assert "out-tool" in html
        assert "out-result" in html
        assert "Market is open." in html
        assert html.count("<details") == html.count("</details>")

    def test_plain_text_only(self) -> None:
        events = [_block("text", "Just some plain text.")]
        html = format_events(events)
        assert "out-text" in html
        assert "Just some plain text." in html

    def test_empty_events(self) -> None:
        html = format_events([])
        assert html == ""

    def test_no_output(self) -> None:
        events = [_block("text", "No output")]
        html = format_events(events)
        assert "No output" in html

    def test_cycle_error_event(self) -> None:
        events = [
            _block("thinking", "Let me check."),
            _block("error", "Command failed with exit code 1"),
        ]
        html = format_events(events)
        assert "out-cycle-error" in html
        assert "Command failed with exit code 1" in html

    def test_parent_tool_use_id_triggers_header(self) -> None:
        """format_events renders subagent header when parent_tool_use_id matches tool_call_id."""
        events = [
            _block(
                "tool_call", '{"data": "request"}', tool_name="researcher", tool_call_id="tu-main-1"
            ),
            _block("text", "Research result: pattern found", parent_tool_use_id="tu-main-1"),
        ]
        html = format_events(events)

        # Should contain the subagent header div
        assert "out-subagent-header" in html
        assert "researcher" in html

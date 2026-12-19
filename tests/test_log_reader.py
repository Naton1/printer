"""Tests for dashboard log reader."""

from __future__ import annotations

from pathlib import Path

from printer.dashboard.log_reader import (
    LEVEL_ORDER,
    LogEntry,
    matches_filter,
    parse_line,
    read_new_lines,
    read_tail,
    render_log_html,
)


class TestParseLine:
    def test_standard_structlog_line(self) -> None:
        line = (
            "2026-01-02T03:04:05.000001Z [info     ] cycle_completed"
            "                component=tracking_store cycle_id=000000000c01"
            " session_id=000000000a01 strategy=example-stock-trader"
        )
        entry = parse_line(line)
        assert entry.timestamp == "2026-01-02T03:04:05.000001Z"
        assert entry.level == "info"
        assert entry.event == "cycle_completed"
        assert entry.strategy == "example-stock-trader"
        assert entry.component == "tracking_store"

    def test_warning_line(self) -> None:
        line = (
            "2026-01-02T03:04:05.000002Z [warning  ] reconcile_order_fetch_failed"
            "   component=virtual_book error='some error' strategy=dry-run-codex"
        )
        entry = parse_line(line)
        assert entry.level == "warning"
        assert entry.strategy == "dry-run-codex"
        assert entry.component == "virtual_book"

    def test_error_line(self) -> None:
        line = (
            "2026-01-02T03:04:05.000003Z [error    ] agent_failed"
            "                   component=codex_harness strategy=dry-run-codex"
        )
        entry = parse_line(line)
        assert entry.level == "error"
        assert entry.event == "agent_failed"

    def test_httpx_line_no_strategy(self) -> None:
        line = (
            "2026-01-02T03:04:05.000004Z [info     ] HTTP Request: GET"
            ' https://broker.example/v2/clock "HTTP/1.1 200 OK"'
        )
        entry = parse_line(line)
        assert entry.level == "info"
        assert entry.strategy is None
        assert entry.event == (
            'HTTP Request: GET https://broker.example/v2/clock "HTTP/1.1 200 OK"'
        )

    def test_httpx_line_with_query_params(self) -> None:
        line = (
            "2026-01-02T03:04:05.000005Z [info     ] HTTP Request: GET"
            " https://exchange.example/v2/orders?limit=200"
            ' "HTTP/1.1 200 OK"'
        )
        entry = parse_line(line)
        assert entry.strategy is None
        assert "limit" not in dict(entry.key_values)
        assert "limit=200" in entry.event

    def test_uvicorn_line(self) -> None:
        line = "2026-01-02T03:04:05.000006Z [info     ] Waiting for application startup."
        entry = parse_line(line)
        assert entry.level == "info"
        assert entry.event == "Waiting for application startup."

    def test_unparseable_line(self) -> None:
        line = "  some traceback line"
        entry = parse_line(line)
        assert entry.level == "info"  # fallback
        assert entry.raw == line
        assert entry.timestamp == ""

    def test_debug_level(self) -> None:
        line = "2026-03-06T00:00:00Z [debug    ] some_debug_event"
        entry = parse_line(line)
        assert entry.level == "debug"
        assert entry.level_num == 0

    def test_level_ordering(self) -> None:
        assert LEVEL_ORDER["debug"] < LEVEL_ORDER["info"]
        assert LEVEL_ORDER["info"] < LEVEL_ORDER["warning"]
        assert LEVEL_ORDER["warning"] < LEVEL_ORDER["error"]
        assert LEVEL_ORDER["error"] < LEVEL_ORDER["critical"]

    def test_level_num_property(self) -> None:
        entry = parse_line("2026-01-01T00:00:00Z [warning  ] test")
        assert entry.level_num == 2

    def test_empty_line(self) -> None:
        entry = parse_line("")
        assert isinstance(entry, LogEntry)
        assert entry.raw == ""


_NGINX_401 = (
    "2026-01-02T03:04:05.000007Z [error    ] cycle_setup_failed             cycle=1 "
    "error='Alpaca API error 401: <html>\\r\\n</html>\\r\\n' session_id=s1 strategy=noop\n"
    "Traceback (most recent call last):\n"
    '  File "client.py", line 305, in _request\n'
    "printer.brokers.alpaca.client.AlpacaAPIError: Alpaca API error 401: <html>\n"
    "<head><title>401 Authorization Required</title></head>\n"
    "<body>\n"
    "<hr><center>nginx</center>\n"
    "</body>\n"
    "</html>\n"
    "2026-01-02T03:04:06.000000Z [info     ] portfolio_snapshot             "
    "session_id=s1 strategy=noop\n"
)


class TestReadTail:
    def test_reads_last_n_lines(self, tmp_path: Path) -> None:
        log_file = tmp_path / "test.log"
        lines = [f"2026-01-01T00:00:{i:02d}Z [info     ] event_{i}\n" for i in range(20)]
        log_file.write_text("".join(lines))

        entries, pos = read_tail(log_file, max_lines=5)
        assert len(entries) == 5
        assert entries[0].event == "event_15"
        assert entries[-1].event == "event_19"
        assert pos == log_file.stat().st_size

    def test_file_with_fewer_lines_than_max(self, tmp_path: Path) -> None:
        log_file = tmp_path / "test.log"
        log_file.write_text(
            "2026-01-01T00:00:00Z [info     ] first\n2026-01-01T00:00:01Z [info     ] second\n"
        )

        entries, _pos = read_tail(log_file, max_lines=100)
        assert len(entries) == 2
        assert entries[0].event == "first"
        assert entries[1].event == "second"

    def test_nonexistent_file(self, tmp_path: Path) -> None:
        entries, pos = read_tail(tmp_path / "nope.log")
        assert entries == []
        assert pos == 0

    def test_empty_file(self, tmp_path: Path) -> None:
        log_file = tmp_path / "empty.log"
        log_file.write_text("")

        entries, pos = read_tail(log_file)
        assert entries == []
        assert pos == 0


class TestReadNewLines:
    def test_reads_appended_lines(self, tmp_path: Path) -> None:
        log_file = tmp_path / "test.log"
        initial = "2026-01-01T00:00:00Z [info     ] first\n"
        log_file.write_text(initial)
        start_pos = len(initial.encode())

        # Append more
        with open(log_file, "a") as f:
            f.write("2026-01-01T00:00:01Z [warning  ] second\n")
            f.write("2026-01-01T00:00:02Z [error    ] third\n")

        entries, new_pos = read_new_lines(log_file, start_pos)
        assert len(entries) == 2
        assert entries[0].level == "warning"
        assert entries[1].level == "error"
        assert new_pos > start_pos

    def test_no_new_data(self, tmp_path: Path) -> None:
        log_file = tmp_path / "test.log"
        log_file.write_text("2026-01-01T00:00:00Z [info     ] only\n")
        size = log_file.stat().st_size

        entries, new_pos = read_new_lines(log_file, size)
        assert entries == []
        assert new_pos == size

    def test_handles_truncation(self, tmp_path: Path) -> None:
        log_file = tmp_path / "test.log"
        log_file.write_text("x" * 1000 + "\n")

        # Pass a position beyond current file size (simulates truncation)
        entries, new_pos = read_new_lines(log_file, 5000)
        assert entries == []
        assert new_pos < 5000  # Reset to current size

    def test_nonexistent_file(self, tmp_path: Path) -> None:
        entries, pos = read_new_lines(tmp_path / "nope.log", 100)
        assert entries == []
        assert pos == 100


class TestLevelCarry:
    """Unparsed lines (tracebacks) inherit the preceding parsed line's level, so
    they stay visible under the same filter as their header."""

    _ERROR_BLOCK = (
        "2026-01-01T00:00:00Z [error    ] agent_failed  strategy=x\n"
        "Traceback (most recent call last):\n"
        '  File "/app/printer/core.py", line 42, in run\n'
        "ValueError: boom\n"
    )

    def test_read_tail_traceback_inherits_error_level(self, tmp_path: Path) -> None:
        log_file = tmp_path / "test.log"
        log_file.write_text(self._ERROR_BLOCK)

        entries, _pos = read_tail(log_file)
        assert [e.level for e in entries] == ["error", "error", "error", "error"]
        assert all(matches_filter(e, LEVEL_ORDER["error"], "") for e in entries), (
            "traceback lines must stay visible under the error filter"
        )

    def test_read_tail_parsed_line_resets_carry(self, tmp_path: Path) -> None:
        log_file = tmp_path / "test.log"
        log_file.write_text(
            self._ERROR_BLOCK + "2026-01-01T00:00:01Z [info     ] recovered\nplain line\n"
        )

        entries, _pos = read_tail(log_file)
        assert entries[-2].level == "info"
        assert entries[-1].level == "info"  # inherits from the info line, not the error

    def test_read_new_lines_traceback_inherits_error_level(self, tmp_path: Path) -> None:
        log_file = tmp_path / "test.log"
        log_file.write_text(self._ERROR_BLOCK)

        entries, _pos = read_new_lines(log_file, 0)
        assert [e.level for e in entries] == ["error", "error", "error", "error"]

    def test_read_new_lines_threads_prev_level_across_batches(self, tmp_path: Path) -> None:
        log_file = tmp_path / "test.log"
        header = "2026-01-01T00:00:00Z [error    ] agent_failed\n"
        log_file.write_text(header)
        entries, pos = read_new_lines(log_file, 0)
        assert entries[-1].level == "error"

        # The traceback body arrives in a later batch — prev_level carries it.
        with open(log_file, "a") as f:
            f.write("Traceback (most recent call last):\nValueError: boom\n")
        entries, _pos = read_new_lines(log_file, pos, entries[-1])
        assert [e.level for e in entries] == ["error", "error"]

    def test_continuation_lines_belong_to_their_record(self, tmp_path: Path) -> None:
        """A traceback, here ending in a broker's HTML error page, is part of the record
        above it: its level, event, strategy and component, never an event of its own."""
        log_file = tmp_path / "test.log"
        log_file.write_text(_NGINX_401)
        entries, _ = read_tail(log_file)
        assert [e.event for e in entries] == ["cycle_setup_failed"] * 9 + ["portfolio_snapshot"]
        assert {(e.level, e.strategy) for e in entries[:9]} == {("error", "noop")}

    def test_a_record_carries_across_live_tail_reads(self, tmp_path: Path) -> None:
        log_file = tmp_path / "test.log"
        head, _, body = _NGINX_401.partition("Traceback")
        log_file.write_text(head)
        entries, pos = read_new_lines(log_file, 0)
        with open(log_file, "a") as f:
            f.write("Traceback" + body)
        more, _ = read_new_lines(log_file, pos, entries[-1])
        assert [e.event for e in more] == ["cycle_setup_failed"] * 8 + ["portfolio_snapshot"]

    def test_read_new_lines_without_prev_level_defaults_to_info(self, tmp_path: Path) -> None:
        log_file = tmp_path / "test.log"
        log_file.write_text("orphan continuation line\n")

        entries, _pos = read_new_lines(log_file, 0)
        assert entries[0].level == "info"


class TestKeyValues:
    def test_extracts_simple_kv_pairs(self) -> None:
        line = (
            "2026-01-02T03:04:05.000001Z [info     ] cycle_completed"
            "                component=tracking_store cycle_id=000000000c01"
            " strategy=example-stock-trader"
        )
        entry = parse_line(line)
        kv_dict = dict(entry.key_values)
        assert kv_dict["component"] == "tracking_store"
        assert kv_dict["cycle_id"] == "000000000c01"
        assert kv_dict["strategy"] == "example-stock-trader"

    def test_extracts_quoted_values(self) -> None:
        line = (
            "2026-01-02T03:04:05.000002Z [warning  ] reconcile_order_fetch_failed"
            "   component=virtual_book error='some error' strategy=dry-run-codex"
        )
        entry = parse_line(line)
        kv_dict = dict(entry.key_values)
        assert kv_dict["error"] == "some error"

    def test_unparsed_line_has_empty_kv(self) -> None:
        entry = parse_line("  some traceback line")
        assert entry.key_values == ()

    def test_no_kv_pairs(self) -> None:
        entry = parse_line("2026-01-01T00:00:00Z [info     ] simple_event")
        assert entry.key_values == ()


class TestRenderLogHtml:
    def test_structured_spans(self) -> None:
        line = (
            "2026-01-02T03:04:05.000008Z [info     ] sleeping  cycle=23"
            " strategy=example-stock-trader"
        )
        entry = parse_line(line)
        html = render_log_html(entry)
        assert 'class="log-ts"' in html
        assert 'class="log-badge log-badge-info"' in html
        assert 'class="log-event"' in html
        assert ">sleeping<" in html
        assert "01/02 03:04:05" in html
        assert "data-raw=" in html

    def test_ordinary_line_renders_unchanged(self) -> None:
        entry = parse_line("2026-01-02T03:04:05.000008Z [info     ] sleeping  cycle=23")
        assert render_log_html(entry) == (
            '<div class="log-line log-info"'
            ' data-raw="2026-01-02T03:04:05.000008Z [info     ] sleeping  cycle=23">'
            '<span class="log-ts" title="2026-01-02T03:04:05.000008Z">01/02 03:04:05</span>'
            ' <span class="log-badge log-badge-info">INF</span>'
            ' <span class="log-event">sleeping</span>'
            ' <span class="log-kv"><span class="log-key">cycle</span>='
            '<span class="log-val">23</span></span>'
            ' <span class="log-copy" onclick="copyLogLine(this)">&#x2398;</span></div>'
        )

    def test_markup_first_token_is_escaped(self) -> None:
        """The page and its live tail both render through render_log_html."""
        entry = parse_line("aaaaa<bc<d<style>x{} [info     ] event")
        html = render_log_html(entry)
        assert "<style" not in html
        title = "aaaaa&lt;bc&lt;d&lt;style&gt;x{}"
        assert f'<span class="log-ts" title="{title}">&lt;b/&lt;d style&gt;x{{</span>' in html

    def test_fallback_uses_raw_class(self) -> None:
        entry = parse_line('  File "/some/path.py", line 42')
        html = render_log_html(entry)
        assert "log-raw" in html
        assert "&quot;" in html
        assert "data-raw=" in html

    def test_html_escapes_values(self) -> None:
        line = "2026-01-01T00:00:00Z [info     ] event  msg=<script>alert(1)</script>"
        entry = parse_line(line)
        html = render_log_html(entry)
        assert "<script>" not in html
        assert "&lt;script&gt;" in html

    def test_warning_level_badge(self) -> None:
        line = "2026-01-01T00:00:00Z [warning  ] test_warn  key=val"
        entry = parse_line(line)
        html = render_log_html(entry)
        assert "log-badge-warning" in html
        assert "WRN" in html

    def test_error_level_badge(self) -> None:
        line = "2026-01-01T00:00:00Z [error    ] test_err"
        entry = parse_line(line)
        html = render_log_html(entry)
        assert "log-badge-error" in html
        assert "ERR" in html


class TestMatchesFilterComponent:
    def test_component_filter_match(self) -> None:
        entry = parse_line(
            "2026-01-01T00:00:00Z [info     ] test  component=virtual_book strategy=x"
        )
        assert matches_filter(entry, 0, "", "virtual_book") is True

    def test_component_filter_mismatch(self) -> None:
        entry = parse_line(
            "2026-01-01T00:00:00Z [info     ] test  component=virtual_book strategy=x"
        )
        assert matches_filter(entry, 0, "", "orchestrator") is False

    def test_component_filter_empty_matches_all(self) -> None:
        entry = parse_line("2026-01-01T00:00:00Z [info     ] test  component=virtual_book")
        assert matches_filter(entry, 0, "", "") is True

    def test_combined_filters(self) -> None:
        entry = parse_line(
            "2026-01-01T00:00:00Z [warning  ] test  component=risk strategy=example-stock-trader"
        )
        assert matches_filter(entry, 2, "example-stock-trader", "risk") is True
        assert matches_filter(entry, 3, "example-stock-trader", "risk") is False  # level too high


class TestMatchesFilterEvent:
    def test_event_filter_match(self) -> None:
        entry = parse_line(
            "2026-01-01T00:00:00Z [warning  ] agent_feedback  category=observation strategy=x"
        )
        assert matches_filter(entry, 0, "", "", "agent_feedback") is True

    def test_event_filter_mismatch(self) -> None:
        entry = parse_line("2026-01-01T00:00:00Z [info     ] cycle_started  strategy=x")
        assert matches_filter(entry, 0, "", "", "agent_feedback") is False

    def test_event_filter_empty_matches_all(self) -> None:
        entry = parse_line("2026-01-01T00:00:00Z [info     ] cycle_started  strategy=x")
        assert matches_filter(entry, 0, "", "", "") is True

    def test_combined_with_event(self) -> None:
        line = (
            "2026-01-01T00:00:00Z [warning  ] agent_feedback"
            "  category=issue strategy=example-stock-trader component=mcp"
        )
        entry = parse_line(line)
        assert matches_filter(entry, 2, "example-stock-trader", "mcp", "agent_feedback") is True
        assert matches_filter(entry, 2, "example-stock-trader", "mcp", "cycle_started") is False

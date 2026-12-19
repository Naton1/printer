"""Tests for the shared structlog configuration."""

from __future__ import annotations

import gzip
import logging
from collections.abc import Iterator
from logging.handlers import RotatingFileHandler
from pathlib import Path

import pytest
import structlog

import printer.support.logging as printer_logging
from printer.dashboard.log_reader import read_tail
from printer.support.logging import configure_logging
from printer.support.sandbox_denials import DenialSource, classify


@pytest.fixture
def log_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Path]:
    """Configure logging to a throwaway file, restoring global state afterwards."""
    monkeypatch.setattr("printer.support.logging.LOG_PATH", tmp_path / "logs" / "test.log")
    root = logging.getLogger()
    saved_handlers = root.handlers[:]
    saved_level = root.level
    saved_config = structlog.get_config()
    configure_logging(stderr=True, file=True)
    added_handlers = root.handlers[:]
    try:
        yield printer_logging.LOG_PATH
    finally:
        for handler in added_handlers:
            handler.close()
        root.handlers[:] = saved_handlers
        root.setLevel(saved_level)
        structlog.configure(**saved_config)


def _log_exception_with_bulky_locals() -> None:
    """Emit one ``exc_info=True`` warning from a deep stack holding large locals."""
    # Bound to a name so the literal stays off the traceback's source lines —
    # the sentinel can then only reach the output via a locals dump.
    haystack = "SENTINEL_LOCAL_" + "x" * 20_000

    def descend(depth: int, payload: str) -> None:
        if depth == 0:
            raise RuntimeError("Claude Code returned an error result: success")
        descend(depth - 1, payload)

    try:
        descend(12, haystack)
    except RuntimeError:
        structlog.get_logger().bind(component="role_run").warning(
            "summarize_failed", exc_info=True, session_id="a5a8de978050"
        )


def test_traceback_rendering_is_compact(log_file: Path) -> None:
    """Tracebacks render as plain frames, not a rich per-frame locals dump."""
    _log_exception_with_bulky_locals()

    written = log_file.read_text()
    assert "summarize_failed" in written
    assert "RuntimeError: Claude Code returned an error result: success" in written
    assert "_log_exception_with_bulky_locals" in written  # frames still present
    assert "SENTINEL_LOCAL_" not in written  # locals are not dumped
    assert "\x1b[" not in written  # no ANSI escapes in the file handler
    assert len(written) < 8_192, f"traceback record grew to {len(written)} bytes"


def test_traceback_does_not_swamp_the_dashboard_log_tail(log_file: Path) -> None:
    """One traceback costs a handful of lines of the reader's fixed tail budget."""
    _log_exception_with_bulky_locals()

    entries, _ = read_tail(log_file)
    assert len(entries) < 40
    assert entries[0].event == "summarize_failed"
    assert entries[0].component == "role_run"


def test_a_quoted_denial_record_is_no_new_denial(log_file: Path) -> None:
    """The ops monitor greps this log: the denial scan skips the records it quotes, here
    as the real renderer writes them, behind grep's file and line prefix."""
    denied = "ls: cannot open directory '/home/printer/.printer-homes/S1/..': Permission denied"
    structlog.get_logger().warning("sandbox_denial", kind="denied", line=denied, role="agent")
    quoted = "\n".join(
        f"{log_file}:{n}:{line}" for n, line in enumerate(log_file.read_text().splitlines(), 1)
    )
    assert "sandbox_denial" in quoted
    assert classify(DenialSource(None, "ops_monitor", "Bash", quoted)) is None


def test_rotated_segments_are_gzipped(log_file: Path) -> None:
    """Rollover compresses the old segment and shifts it down the .N.gz chain."""
    handler = next(h for h in logging.getLogger().handlers if isinstance(h, RotatingFileHandler))
    log = structlog.get_logger()

    log.info("oldest_segment")
    handler.doRollover()
    log.info("newest_segment")
    handler.doRollover()

    first = log_file.with_name(f"{log_file.name}.1.gz")
    second = log_file.with_name(f"{log_file.name}.2.gz")
    assert not log_file.with_name(f"{log_file.name}.1").exists()  # uncompressed original removed

    assert "newest_segment" in gzip.decompress(first.read_bytes()).decode()
    assert "oldest_segment" in gzip.decompress(second.read_bytes()).decode()


def test_log_level_env_var_wins_and_normalizes(monkeypatch: pytest.MonkeyPatch) -> None:
    from printer.support.logging import _log_level

    monkeypatch.setenv("PRINTER_LOG_LEVEL", "debug")
    assert _log_level() == "DEBUG"
    monkeypatch.setenv("PRINTER_LOG_LEVEL", "WARNING")
    assert _log_level() == "WARNING"

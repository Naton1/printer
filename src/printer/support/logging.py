"""Shared structlog configuration."""

import gzip
import logging
import shutil
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

import structlog

from printer.support.paths import LOG_PATH


def _gzip_namer(default_name: str) -> str:
    return f"{default_name}.gz"


def _gzip_rotator(source: str, dest: str) -> None:
    """Compress a rolled-over segment so retention scales with the disk budget.

    Runs synchronously on whichever thread emits the triggering record, so level 6
    over 9: ~13x vs ~14x compression for a quarter of the stall (see backup.py).
    """
    with Path(source).open("rb") as raw, gzip.open(dest, "wb", compresslevel=6) as gz:
        shutil.copyfileobj(raw, gz)
    Path(source).unlink()


def _log_level() -> str:
    """Root log level: PRINTER_LOG_LEVEL from the process env or .env, else INFO.

    DEBUG opt-in for investigations — the many logger.debug diagnostics (skip
    reasons, swallowed-exception traces) are otherwise never emitted.
    """
    from printer.config import merged_env

    return (merged_env().get("PRINTER_LOG_LEVEL") or "INFO").upper()


def console_renderer(*, colors: bool) -> structlog.dev.ConsoleRenderer:
    """How a log line renders: in color to a terminal, plain to the log file the
    Logs page parses."""
    return structlog.dev.ConsoleRenderer(
        colors=colors,
        # rich (structlog's default when installed) dumps every frame's
        # locals and emits ANSI regardless of `colors` — ~125 KB a record.
        exception_formatter=structlog.dev.plain_traceback,
    )


def configure_logging(*, stderr: bool = False, file: bool = True) -> None:
    """Configure structlog with standard processors.

    Uses the stdlib bridge so that all loggers (including uvicorn's) render
    through the same structlog processor chain.

    Args:
        stderr: Write logs to stderr instead of stdout. Required for the
                MCP server where structured logging must not interfere with HTTP transport.
    """
    shared_processors: list[structlog.types.Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso"),
    ]

    def _make_formatter(*, colors: bool = True) -> structlog.stdlib.ProcessorFormatter:
        return structlog.stdlib.ProcessorFormatter(
            foreign_pre_chain=shared_processors,
            processors=[
                structlog.stdlib.ProcessorFormatter.remove_processors_meta,
                console_renderer(colors=colors),
            ],
        )

    handler = logging.StreamHandler(sys.stderr if stderr else sys.stdout)
    handler.setFormatter(_make_formatter(colors=True))

    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)

    if file:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(LOG_PATH, maxBytes=10_485_760, backupCount=20)
        file_handler.namer = _gzip_namer
        file_handler.rotator = _gzip_rotator
        file_handler.setFormatter(_make_formatter(colors=False))
        root.addHandler(file_handler)

    root.setLevel(_log_level())
    logging.getLogger("httpx").setLevel(logging.WARNING)
    # uvicorn's access log is silenced at its own entry point — its log_level
    # would override anything set here.

    structlog.configure(
        processors=[
            *shared_processors,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )

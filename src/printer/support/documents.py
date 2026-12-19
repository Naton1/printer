"""Document detection and text extraction — PDFs, Office files, and text — and image OCR.

Classifies raw bodies by Content-Type with magic-byte fallback, then reads PDFs
with a ``PdfReader`` (support/pdf_reader.py), Office files as markdown via
MarkItDown, and images by RapidOCR, only ever in a worker process
(support/document_worker.py says why).
"""

from __future__ import annotations

import asyncio
import codecs
import contextlib
import io
import itertools
import json
import os
import re
import sys
import tempfile
import zipfile
from collections.abc import AsyncIterator, Iterator
from enum import Enum, auto
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

import structlog
from fastmcp.exceptions import ToolError

from printer.support.ocr import OcrUnavailableError
from printer.support.proc import POSIX, kill_process_tree, run_capped
from printer.support.proc_memory import process_memory_bytes, to_mb
from printer.support.sandbox import parser_spawn
from printer.support.scan import replace_blocks
from printer.support.utils import cancel_and_gather, error_text

if TYPE_CHECKING:
    from printer.config import Settings

logger = structlog.get_logger()

OfficeKind = Literal["docx", "pptx", "xlsx"]
# Supported document kinds that we can extract markdown from.
DocKind = Literal["html", "text", "pdf", OfficeKind]
# What a worker reads.
type _ReadKind = Literal["pdf", "image", "html", OfficeKind]

# File magic bytes for content sniffing when Content-Type is missing or wrong.
_PDF_MAGIC = b"%PDF-"
_ZIP_MAGIC = b"PK\x03\x04"


def detect_kind(content_type: str, body: bytes) -> DocKind:
    """Classify a response body. Raises ToolError for unsupported types.

    Content-Type wins when known; magic bytes fall back when missing or wrong
    (CDNs frequently mislabel binary downloads as octet-stream or text/plain).
    """
    ct = content_type.split(";", 1)[0].strip().lower()

    if ct in {"text/html", "application/xhtml+xml"}:
        return "html"
    if ct == "application/pdf":
        return "pdf"
    if ct == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
        return "docx"
    if ct == "application/vnd.openxmlformats-officedocument.presentationml.presentation":
        return "pptx"
    if ct == "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet":
        return "xlsx"
    if (
        ct.startswith("text/")
        or ct in {"application/json", "application/xml", "application/csv", "application/x-csv"}
        or ct.endswith(("+json", "+xml"))
    ):
        return "text"
    if ct in {
        "application/msword",
        "application/vnd.ms-excel",
        "application/vnd.ms-powerpoint",
    }:
        raise ToolError(
            f"Failed to fetch webpage: legacy Office format ({ct}) — find the "
            "modern (.docx/.pptx/.xlsx) or HTML version of the same document."
        )
    if ct.startswith(("image/", "audio/", "video/")):
        raise ToolError(
            f"Failed to fetch webpage: {ct} content — fetch_webpage handles "
            "text formats only (HTML, JSON, plain text, PDF, .docx/.pptx/.xlsx)."
        )

    if body[:5] == _PDF_MAGIC:
        return "pdf"
    if body[:4] == _ZIP_MAGIC:
        return _identify_office_zip(body)

    if not ct and b"\x00" not in body[:1024]:
        return "html"
    # Unrecognized non-empty type (octet-stream and friends): CDNs and data
    # portals routinely mislabel CSV/JSON exports as binary. Sniff for real
    # text instead of allowlisting each mislabel as it appears.
    if _looks_textual(body):
        return "text"

    raise ToolError(
        f"Failed to fetch webpage: unsupported content "
        f"(Content-Type: {ct or 'unknown'}, {len(body)} bytes) — fetch_webpage "
        "handles HTML, JSON, plain text, PDF, and modern Office "
        "(.docx/.pptx/.xlsx) only."
    )


def _looks_textual(body: bytes) -> bool:
    """True when *body* reads as text: valid UTF-8, no NULs, few control chars.

    Bare NUL-absence is not enough — woff2 fonts, among others, would pass it.
    The incremental decoder buffers a multibyte char split by the sample
    boundary instead of raising, while still rejecting genuinely invalid bytes.
    """
    head = body[:4096]
    if not head or b"\x00" in head:
        return False
    try:
        text = codecs.getincrementaldecoder("utf-8")().decode(head, final=len(body) <= len(head))
    except UnicodeDecodeError:
        return False
    return not _looks_corrupted(text)


def _identify_office_zip(body: bytes) -> DocKind:
    """Peek inside a ZIP body to identify which Office format it is."""
    try:
        with zipfile.ZipFile(io.BytesIO(body)) as z:
            names = z.namelist()
    except zipfile.BadZipFile as e:
        raise ToolError(f"Failed to fetch webpage: malformed ZIP archive ({e})") from e
    if any(n.startswith("word/") for n in names):
        return "docx"
    if any(n.startswith("ppt/") for n in names):
        return "pptx"
    if any(n.startswith("xl/") for n in names):
        return "xlsx"
    raise ToolError(
        "Failed to fetch webpage: response is a generic ZIP archive (not an "
        "Office document) — fetch_webpage cannot read arbitrary ZIPs."
    )


def _looks_corrupted(text: str) -> bool:
    """True if `text` has null bytes or a high ratio of binary control characters."""
    if "\x00" in text:
        return True
    sample = text[:2000]
    if not sample:
        return False
    non_printable = sum(1 for c in sample if ord(c) < 0x20 and c not in "\t\n\r")
    return non_printable / len(sample) > 0.05


def _is_image_only(text: str) -> bool:
    """True iff the markdown contains image refs but ~no prose after stripping markup."""
    if next(_image_refs(text), None) is None:
        return False
    prose = replace_blocks(text, "<!--", "-->", lambda _: "")
    kept: list[str] = []
    at = 0
    for begin, end in _image_refs(prose):
        kept.append(prose[at:begin])
        at = end
    kept.append(prose[at:])
    return len(re.sub(r"\s+", " ", "".join(kept)).strip()) < 50


def _image_refs(text: str) -> Iterator[tuple[int, int]]:
    """Where each markdown image reference ``![alt](target)`` in *text* starts and ends,
    as ``!\\[[^\\]]*\\]\\([^)]+\\)`` finds them, in one scan: the pattern rereads the rest
    of the text from every ``![`` left open (support/scan.py)."""
    at = 0
    while (begin := text.find("![", at)) != -1:
        close = text.find("]", begin + 2)
        if close == -1:
            return
        if text.startswith("(", close + 1):
            end = text.find(")", close + 2)
            if end == -1:
                return
            if end > close + 2:
                yield begin, end + 1
                at = end + 1
                continue
        # Every opener before this "]" fails at it the same way.
        at = close + 1


_IMAGE_ONLY_NOTE = (
    "[NOTE: this document appears to be image-only — slides/pages "
    "contain images but no extractable text. For textual content, "
    "try a transcript, press release, or accompanying filing.]\n\n"
)


def _quality_note(text: str, kind: DocKind) -> str:
    """Reject corrupted extraction; return a note to prepend when it's image-only, else ""."""
    if _looks_corrupted(text):
        raise ToolError(
            f"Failed to parse {kind}: extracted content looks corrupted — "
            "the document may be malformed, encrypted, or password-protected. "
            "Try a different source."
        )
    return _IMAGE_ONLY_NOTE if _is_image_only(text) else ""


# ── Worker ───────────────────────────────────────────────────────────────

# Generous: the worker stops near its budget, so these only catch a runaway.
_WORKER_STDOUT_CAP = 32 * 1024 * 1024
_WORKER_STDERR_CAP = 256 * 1024
# The worker parses untrusted documents, so it gets no credentials — only what
# Python and the OCR engines look up.
_WORKER_ENV_KEYS = (
    "PATH",
    "HOME",
    "TMPDIR",
    "LANG",
    "LC_ALL",
    "TESSDATA_PREFIX",
    "MALLOC_ARENA_MAX",
    "ORT_DISABLE_TELEMETRY",
)
# The text read takes up to about 0.1 s a real page (seconds on a page of a million
# glyphs); this only bounds a reader that hangs.
_TEXT_TIMEOUT_S = 15.0
# A web page's read, from when it gets its slot, within its own deadline: a slow page
# takes tens of seconds on a small busy host, and a page that runs past this holds up
# every page queued behind it.
_HTML_RUN_S = 45.0
# The caps stop a runaway worker; they aren't a budget the host can hold all at once.
# A PDF's full read is the heaviest legitimate read and stays under 1 GB; every cap
# reached at once, beside the server and the agent processes, is more than a small
# host has.
_WORKER_MEMORY_CAP = 1_200_000_000
# Real pages peaked at 234 MB read at the 4,000,000-character limit beside other reads
# (32-204 MB alone); only floods of bare tags go past this. The page worker adds about
# 0.23 GB on real pages, 0.4 GB at this cap.
_HTML_MEMORY_CAP = 400_000_000
# Polled, so a fast-growing worker is killed past the cap: 120-170 MB past on a text
# bomb. PDFium inflates a page's content stream whole before reading it; in the image
# a 1 GB stream peaked at 2.08 GB, and a 4 GB one (a 4.2 MB file) reached 3.3 GB before
# the kill. Only the worker dies; the server and the container were never at risk.
_MEMORY_POLL_S = 0.25
# A page's error in the conversion log, at most: the worker's own error text is as long.
_PAGE_ERROR_CHARS = 300
# Pages whose errors the conversion log names; it counts the rest.
_LOGGED_PAGE_ERRORS = 20

type _WorkerMode = Literal["pdf", "pdf_text", "office", "image", "html"]


class PageSpan(NamedTuple):
    """A PDF read from page 1 through ``read`` of ``total``."""

    read: int
    total: int

    @property
    def truncated(self) -> bool:
        return self.read < self.total

    def describe(self) -> str:
        span = "page 1" if self.read == 1 else f"pages 1\u2013{self.read}"
        return f"{span} of {self.total}"


class _Opened(NamedTuple):
    """What a PDF worker wrote once the PDF opened."""

    page_count: int
    marker: str  # its reader's, before each run of pages not read in full


class _Page(NamedTuple):
    text: str
    full: bool  # False: the reader's text read, or a full read that fell back to it
    error: str | None  # what degraded a full read


class _Ended(Enum):
    """How a worker's run ended."""

    EXITED = auto()  # by itself, with status 0
    BUSY = auto()  # kept waiting for its slot until too late to read in time
    NOT_STARTED = auto()  # the system wouldn't start it
    TIMED_OUT = auto()  # killed at its deadline
    OVER_MEMORY = auto()  # killed past its memory cap
    CRASHED = auto()  # exited with an error status, or by a signal


class _WorkerRun(NamedTuple):
    """How a worker's run ended, the records it wrote before that, and its memory
    watch's highest reading."""

    ended: _Ended
    records: list[dict[str, Any]]
    peak_mb: int | None = None

    def written(self, key: str) -> Any:
        """What the worker wrote under *key*, or None."""
        return next((record[key] for record in self.records if key in record), None)


class _PdfPages(NamedTuple):
    """What a PDF worker wrote: its opening record, and the pages it read."""

    opened: _Opened | None  # None: it never opened the PDF
    pages: list[_Page]
    slowest_page_s: float | None


def _pdf_pages(run: _WorkerRun) -> _PdfPages:
    opened = None
    pages: list[_Page] = []
    seconds: list[float] = []
    for record in run.records:
        if "page_count" in record:
            opened = _Opened(record["page_count"], record["marker"])
        elif "page" in record:
            pages.append(_Page(record["text"], record["full"], record["error"]))
            seconds.append(record["seconds"])
    return _PdfPages(opened, pages, max(seconds, default=None))


class NotReadError(ToolError):
    """A document that wasn't read for want of a worker, not for anything in it."""


class DocumentConverter:
    """Converts PDFs to text, and Office files to markdown, and reads images' text by
    OCR, within a deadline, parsing them only in worker processes.

    A worker reads a PDF's pages in full for as many leading pages as the deadline
    allows; it is killed there, and a second worker gives the remaining pages the
    reader's text read, under its marker. A full read holds the GIL for seconds per
    page, so in this process it would stall the event loop, and a page in progress
    couldn't be interrupted.
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        # A full read is CPU-bound, so parallel full reads would only push each
        # other past their deadlines.
        self._pdf_slot = asyncio.Semaphore(1)
        # Office files and images, which take seconds, run beside it one at a time (and
        # a PDF's text read, when its full read never got the slot).
        self._quick_slot = asyncio.Semaphore(1)
        # Web pages, far more often read than the rest and from anywhere, read in a
        # slot of their own: a slow one holds up only other pages.
        self._html_slot = asyncio.Semaphore(1)

    async def pdf(self, body: bytes, *, max_chars: int, deadline: float) -> tuple[str, PageSpan]:
        """Text of the leading pages whose text reaches *max_chars*, and the span read.

        *deadline* is on the running loop's clock and bounds the full read,
        including any wait for its worker; the text read after it gets
        ``_TEXT_TIMEOUT_S``. Raises ToolError for an unreadable PDF or one
        without text.
        """
        loop = asyncio.get_running_loop()
        started = loop.time()
        with tempfile.TemporaryDirectory(prefix="printer-pdf-") as tmp:
            path = Path(tmp) / "document.pdf"
            await asyncio.to_thread(path.write_bytes, body)
            # The text read runs in the full read's slot when the full read got it, so it
            # never waits behind an Office file or an image.
            async with self._holding(self._pdf_slot, "pdf", deadline) as wait_s:
                run = (
                    _WorkerRun(_Ended.BUSY, [])
                    if wait_s is None
                    else await self._spawn(path, "pdf", "0", str(max_chars), deadline=deadline)
                )
                if (fatal := run.written("fatal")) is not None:
                    raise _unreadable("pdf", fatal)
                full = _pdf_pages(run)
                pages = full.pages
                budget = max_chars - sum(len(page.text) for page in pages)
                if full.opened is None or (len(pages) < full.opened.page_count and budget > 0):
                    opened, rest = await self._text_pages(
                        path, start=len(pages), budget=budget, slot_held=wait_s is not None
                    )
                    pages = [*pages, *rest]
                else:
                    opened = full.opened
        span = PageSpan(len(pages), opened.page_count)
        full_pages = sum(page.full for page in pages)
        page_errors = {n: page.error for n, page in enumerate(full.pages, 1) if page.error}
        logger.info(
            "pdf_converted",
            pages_read=span.read,
            page_count=opened.page_count,
            full_pages=full_pages,
            text_pages=span.read - full_pages,
            elapsed_s=round(loop.time() - started, 2),
            slowest_page_s=full.slowest_page_s,
            timed_out=run.ended is _Ended.TIMED_OUT,
            worker_wait_s=wait_s,
            page_errors={
                page: error[:_PAGE_ERROR_CHARS]
                for page, error in itertools.islice(page_errors.items(), _LOGGED_PAGE_ERRORS)
            },
            more_page_errors=max(0, len(page_errors) - _LOGGED_PAGE_ERRORS),
            peak_mb=run.peak_mb,
        )
        return _assemble(pages, opened.marker), span

    async def office(self, body: bytes, kind: OfficeKind, *, deadline: float) -> str:
        """An Office file's markdown, read within *deadline* (on the running loop's
        clock), including any wait for its worker. Raises ToolError when it can't be
        read."""
        document = await self._read_whole(body, kind, deadline=deadline)
        return _quality_note(document, kind) + document

    async def image(self, body: bytes, *, deadline: float) -> str:
        """The lines of text OCR finds in an image, newline-joined (``""`` when none),
        read within *deadline* (on the running loop's clock), including any wait for
        its worker. Raises OcrUnavailableError when the OCR model can't load, else
        ToolError when the image can't be read."""
        return await self._read_whole(body, "image", deadline=deadline)

    async def html(self, html: str, *, deadline: float) -> str:
        """A web page's *html* as markdown, converted within *deadline* (on the running
        loop's clock), including any wait for its worker, and within ``_HTML_RUN_S`` of
        getting one. Raises ToolError when it can't be converted."""
        with tempfile.TemporaryDirectory(prefix="printer-html-") as tmp:
            path = Path(tmp) / "document.html"
            # surrogatepass: a rendered page's text can hold a lone surrogate, which the
            # worker reads back as it went.
            await asyncio.to_thread(path.write_bytes, html.encode("utf-8", "surrogatepass"))
            run = await self._in_slot(path, "html", deadline=deadline)
        # Dense markup, not broken: counts against the URL all the same.
        if run.ended is _Ended.OVER_MEMORY:
            raise ToolError(
                "Failed to parse html: the page is too large for the reader. Fetch a narrower URL."
            )
        return _document(run, "html", "html")

    async def _read_whole(
        self, body: bytes, kind: OfficeKind | Literal["image"], *, deadline: float
    ) -> str:
        """*body* read in one piece by the image worker, or else the Office one."""
        mode: _WorkerMode = "image" if kind == "image" else "office"
        with tempfile.TemporaryDirectory(prefix=f"printer-{mode}-") as tmp:
            path = Path(tmp) / f"document.{kind}"
            await asyncio.to_thread(path.write_bytes, body)
            run = await self._in_slot(path, mode, deadline=deadline)
        if (unavailable := run.written("unavailable")) is not None:
            raise OcrUnavailableError(unavailable)
        return _document(run, kind, mode)

    async def _text_pages(
        self, path: Path, *, start: int, budget: int, slot_held: bool
    ) -> tuple[_Opened, list[_Page]]:
        """What the worker wrote on opening the PDF, and the text read of the pages
        from *start* until their total reaches *budget*, within ``_TEXT_TIMEOUT_S``: in
        the slot the caller holds, or else including the wait for the quick one."""
        deadline = asyncio.get_running_loop().time() + _TEXT_TIMEOUT_S
        args = (str(start), str(budget))
        if slot_held:
            run = await self._spawn(path, "pdf_text", *args, deadline=deadline)
        else:
            run = await self._in_slot(path, "pdf_text", *args, deadline=deadline)
        _require_read(run, "pdf", "pdf_text")
        read = _pdf_pages(run)
        if read.opened is None:
            raise _crashed("pdf")
        return read.opened, read.pages

    async def _in_slot(
        self, path: Path, mode: _WorkerMode, *args: str, deadline: float
    ) -> _WorkerRun:
        """A worker's run on *path* with *args* in its mode's slot, all before
        *deadline*; busy when the slot didn't come free by then."""
        slot = self._html_slot if mode == "html" else self._quick_slot
        async with self._holding(slot, mode, deadline) as wait_s:
            if wait_s is None:
                return _WorkerRun(_Ended.BUSY, [])
            if mode != "html":
                return await self._spawn(path, mode, *args, deadline=deadline)
            loop = asyncio.get_running_loop()
            started = loop.time()
            capped = started + _HTML_RUN_S
            run = await self._spawn(path, mode, *args, deadline=min(deadline, capped))
            if run.ended is _Ended.TIMED_OUT and deadline < capped:
                # The budget, spent mostly in the queue, ended the read before its cap.
                logger.warning(
                    "document_worker_busy",
                    mode=mode,
                    worker_wait_s=wait_s,
                    read_s=round(loop.time() - started, 2),
                )
                return _WorkerRun(_Ended.BUSY, [])
            return run

    @contextlib.asynccontextmanager
    async def _holding(
        self, slot: asyncio.Semaphore, mode: _WorkerMode, deadline: float
    ) -> AsyncIterator[float | None]:
        """Holds *slot* for the block once it comes free; yields the seconds waited,
        or None (logged) when it didn't come free before *deadline*."""
        loop = asyncio.get_running_loop()
        queued = loop.time()
        try:
            async with asyncio.timeout_at(deadline):
                await slot.acquire()
        except TimeoutError:
            logger.warning(
                "document_worker_busy", mode=mode, worker_wait_s=round(loop.time() - queued, 2)
            )
            yield None
            return
        try:
            yield round(loop.time() - queued, 2)
        finally:
            slot.release()

    async def _spawn(
        self, path: Path, mode: _WorkerMode, *args: str, deadline: float
    ) -> _WorkerRun:
        """Run support/document_worker.py on *path* with *args* until *deadline*, in a
        slot the caller holds, confined in the container to *path*'s per-call dir (its
        cwd, and its ``TMPDIR``)."""
        timeout = max(0.0, deadline - asyncio.get_running_loop().time())
        argv, spawn_env = parser_spawn(self._settings, path.parent).command(
            [sys.executable, "-I", "-m", "printer.support.document_worker", mode, path.name, *args]
        )
        try:
            proc = await asyncio.create_subprocess_exec(
                *argv,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=path.parent,
                env={
                    **{key: os.environ[key] for key in _WORKER_ENV_KEYS if key in os.environ},
                    **spawn_env,
                },
                start_new_session=POSIX,
            )
        except OSError as e:  # out of processes or memory
            logger.error("document_worker_spawn_failed", mode=mode, error=error_text(e))
            return _WorkerRun(_Ended.NOT_STARTED, [])
        memory = _MemoryWatch(proc, mode)
        watchdog = asyncio.create_task(memory.run())
        try:
            out = await run_capped(
                proc,
                timeout=timeout,
                stdout_cap=_WORKER_STDOUT_CAP,
                stderr_cap=_WORKER_STDERR_CAP,
                reap_stragglers=True,
            )
        finally:
            await cancel_and_gather(watchdog)
        if memory.killed:
            ended = _Ended.OVER_MEMORY
        elif out.timed_out:
            ended = _Ended.TIMED_OUT
        elif proc.returncode != 0:
            ended = _Ended.CRASHED
        else:
            ended = _Ended.EXITED
        if ended in (_Ended.OVER_MEMORY, _Ended.CRASHED):
            logger.warning(
                "document_worker_failed",
                mode=mode,
                exit_code=proc.returncode,
                # The memory cap's kill logs document_worker_over_memory before this.
                over_cap="stdout" if out.stdout_over else "stderr" if out.stderr_over else None,
                stderr=out.stderr[-2000:].decode("utf-8", errors="replace"),
            )
        # The last piece is empty, or a line the kill cut short.
        records = [json.loads(line) for line in out.stdout.split(b"\n")[:-1]]
        return _WorkerRun(ended, records, to_mb(memory.peak))


def _require_read(run: _WorkerRun, kind: _ReadKind, mode: _WorkerMode) -> None:
    """Raises the agent's error unless *run* read the document in time and exited cleanly."""
    if (fatal := run.written("fatal")) is not None:
        raise _unreadable(kind, fatal)
    match run.ended:
        case _Ended.EXITED:
            return
        case _Ended.BUSY:
            raise NotReadError("The reader was busy with other documents. Try again shortly.")
        case _Ended.NOT_STARTED:
            raise NotReadError("The reader couldn't start. Try again shortly.")
        case _Ended.TIMED_OUT:
            logger.warning("document_worker_timed_out", mode=mode)
            raise ToolError(
                f"Failed to parse {kind}: reading its text timed out — the document may be "
                "malformed. Try a different source."
            )
        case _Ended.OVER_MEMORY | _Ended.CRASHED:
            raise _crashed(kind)
        case _:
            raise ValueError(f"unknown ending: {run.ended}")


def _document(run: _WorkerRun, kind: _ReadKind, mode: _WorkerMode) -> str:
    """The document a whole-document worker wrote; else the agent's error."""
    _require_read(run, kind, mode)
    document: str | None = run.written("document")
    if document is None:
        raise _crashed(kind)
    return document


def _unreadable(kind: _ReadKind, fatal: str) -> ToolError:
    return ToolError(f"Failed to parse {kind}: {fatal}")


def _crashed(kind: _ReadKind) -> ToolError:
    return ToolError(
        f"Failed to parse {kind}: the {kind.upper()} reader crashed — the document may be "
        "malformed. Try a different source."
    )


class _MemoryWatch:
    """Polls a worker's memory, keeping its highest reading, and kills its tree once
    a reading passes the cap; the caller then sees a crash."""

    def __init__(self, proc: asyncio.subprocess.Process, mode: _WorkerMode) -> None:
        self._proc = proc
        self._mode = mode
        self._cap = _HTML_MEMORY_CAP if mode == "html" else _WORKER_MEMORY_CAP
        self.peak: int | None = None  # bytes; None without /proc
        self.killed = False

    async def run(self) -> None:
        while True:
            held = process_memory_bytes(self._proc.pid)
            if held is not None:
                self.peak = max(held, self.peak or 0)
                if held > self._cap:
                    break
            await asyncio.sleep(_MEMORY_POLL_S)
        logger.warning(
            "document_worker_over_memory",
            mode=self._mode,
            memory_mb=to_mb(held),
            cap_mb=to_mb(self._cap),
        )
        self.killed = True
        kill_process_tree(self._proc)


def _assemble(pages: list[_Page], marker: str) -> str:
    """Join the pages read, with *marker* before each run of pages that didn't get
    the full read.

    Pages without text are left out; if none have text, raises ToolError.
    """
    kept = [(number, page) for number, page in enumerate(pages, start=1) if page.text.strip()]
    if not kept:
        raise ToolError(
            "Failed to parse pdf: no extractable text — it may be scanned or image-only; "
            "find a text or HTML version."
        )
    note = _quality_note("\n\n".join(page.text.strip() for _, page in kept), "pdf")
    chunks: list[str] = []
    for full, group in itertools.groupby(kept, key=lambda item: item[1].full):
        run = list(group)
        if not full:
            first, last = run[0][0], run[-1][0]
            span = f"Page {first}" if first == last else f"Pages {first}\u2013{last}"
            chunks.append(marker.format(pages=span))
        chunks.extend(page.text.strip() for _, page in run)
    return note + "\n\n".join(chunks)

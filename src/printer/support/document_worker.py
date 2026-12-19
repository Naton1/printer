"""Document reading in a child process: no PDF, Office, image or web-page parser runs in
the server.

The server holds every broker key, so a parser exploit there would reach them
all; here it lands in a process with no credentials. The parent can also kill a
read at its deadline or past its memory cap: a full PDF read runs native code for
seconds a page, holding the GIL.

Run as ``python -I -m printer.support.document_worker <mode> <file> [<start>
<budget>]`` in the file's directory. Writes JSON lines to its
original stdout; ``{"fatal"}`` ends them when the document can't be read. Modes:

- ``pdf``: ``{"page_count", "marker"}`` once the PDF opens, then one ``{"page",
  "text", "full", "seconds", "error"}`` per page from *start*, each as it
  finishes, stopping once the pages written reach *budget* characters; each page
  gets the reader's full read, and ``marker`` is the reader's. ``error`` says what
  went wrong with a page's full read, if anything.
- ``pdf_text``: the same, with each page's text read.
- ``office``: one ``{"document"}``, a .docx, .pptx or .xlsx as markdown.
- ``image``: one ``{"document"}``, the lines of text OCR finds in an image, or
  ``{"unavailable"}`` when the OCR model can't load.
- ``html``: one ``{"document"}``, a web page's HTML as markdown.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, TextIO

from printer.support.pdf_reader import PdfiumReader, PdfReader, ocr_model


def _write(results: TextIO, record: dict[str, Any]) -> None:
    results.write(json.dumps(record, ensure_ascii=False) + "\n")
    results.flush()


def _read_pdf(
    results: TextIO, name: str, reader: type[PdfReader], *, full: bool, start: int, budget: int
) -> None:
    try:
        pdf = reader(name)
    except Exception as e:
        _write(results, {"fatal": f"{type(e).__name__}: {e}"})
        return
    with pdf:
        _write(results, {"page_count": pdf.page_count, "marker": pdf.marker})
        read = pdf.page_reader(full=full)
        written = 0
        for number in range(start, pdf.page_count):
            if written >= budget:
                break
            started = time.monotonic()
            try:
                page = read(number)
            except Exception as e:
                _write(results, {"fatal": f"{type(e).__name__}: {e}"})
                return
            line = {
                "page": number,
                "text": page.text,
                "full": page.full,
                "seconds": round(time.monotonic() - started, 3),
                "error": page.error,
            }
            _write(results, line)
            written += len(page.text)


def _read_office(results: TextIO, name: str) -> None:
    from markitdown import MarkItDown

    try:
        text = MarkItDown().convert_local(name).text_content
    except Exception as e:
        _write(results, {"fatal": f"{type(e).__name__}: {e}"})
        return
    _write(results, {"document": text})


def _read_html(results: TextIO, name: str) -> None:
    from printer.support.text import html_to_markdown

    # Bytes, decoded: text mode would turn each carriage return into a newline.
    html = Path(name).read_bytes().decode("utf-8", "surrogatepass")
    try:
        text = html_to_markdown(html)
    except Exception as e:
        _write(results, {"fatal": f"{type(e).__name__}: {e}"})
        return
    _write(results, {"document": text})


def _read_image(results: TextIO, name: str) -> None:
    try:
        model = ocr_model()
    except Exception as e:
        _write(results, {"unavailable": f"{type(e).__name__}: {e}"})
        return
    try:
        lines = model(Path(name).read_bytes()).txts
    except Exception as e:
        _write(results, {"fatal": f"{type(e).__name__}: {e}"})
        return
    _write(results, {"document": "\n".join(lines or ()).strip()})


def main() -> None:
    mode, name = sys.argv[1], sys.argv[2]
    # Parsers print to stdout; results keep a private copy of it.
    # surrogatepass: a web page's text can hold a lone surrogate, which json.loads reads.
    results = os.fdopen(os.dup(1), "w", encoding="utf-8", errors="surrogatepass")
    os.dup2(2, 1)
    match mode:
        case "pdf" | "pdf_text":
            start, budget = int(sys.argv[3]), int(sys.argv[4])
            full = mode == "pdf"
            _read_pdf(results, name, PdfiumReader, full=full, start=start, budget=budget)
        case "office":
            _read_office(results, name)
        case "image":
            _read_image(results, name)
        case "html":
            _read_html(results, name)
        case _:
            raise ValueError(f"unknown mode: {mode}")


if __name__ == "__main__":
    main()

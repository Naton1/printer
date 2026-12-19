"""PDF reading, a page at a time, in the document worker.

A ``PdfReader`` reads a page in one of two ways. The full read gives the page its
best text and can take seconds; the text read takes milliseconds and stands in for
the pages a full read ran out of time for. A page that didn't get the full read goes
under the reader's marker.

Readers run only in the document worker (support/document_worker.py says why),
which sends the server each page and the reader's marker.
"""

from __future__ import annotations

import ctypes
import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, NamedTuple, Self

import pypdfium2
import pypdfium2.raw as pdfium_c


class PdfPage(NamedTuple):
    text: str
    full: bool  # False: the text read, or a full read that fell back to it
    error: str | None = None  # what degraded a full read


class PdfReader(ABC):
    """An open PDF."""

    # Shown before each run of pages that didn't get the full read; ``{pages}`` reads
    # "Page 3", or "Pages 3-7" with an en dash.
    marker: ClassVar[str]
    page_count: int

    @abstractmethod
    def __init__(self, name: str) -> None:
        """Open the PDF in the file *name*; raises when it can't be read."""

    @abstractmethod
    def page_reader(self, *, full: bool) -> Callable[[int], PdfPage]:
        """How one pass reads a page, by its 0-based number: the full read, or the
        text read. Called once a pass, before its first page."""

    @abstractmethod
    def close(self) -> None: ...

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


# A page whose largest image covers this share of it may show text its text layer
# lacks: charts and tables published as pictures. Smaller images rarely do (on
# prod's PDFs, 2% kept 82% of the text found in pictures, 3% only 63%).
_PICTURE_SHARE = 0.02
_PICTURES_MARKER = "[Text read by OCR from this page's images:]"
_OCR_DPI = 150
# RapidOCR shrinks an image to this on its longest side, so a larger render (a
# poster-size page would take gigabytes) only costs memory.
_OCR_MAX_SIDE_PX = 2000
_BLANK_LEVEL = 250  # of 255: a render no darker than this is blank


class PdfiumReader(PdfReader):
    """Each page's text layer, by PDFium. The full read also OCRs a page without a
    text layer, and the pictures on a page whose largest image is sizeable."""

    marker = "[{pages} below: text layer only — text in scans and images not read.]"

    def __init__(self, name: str) -> None:
        # By name, so PDFium reads the file from disk rather than a copy in memory.
        self._doc = pypdfium2.PdfDocument(name)
        self.page_count = len(self._doc)
        self._ocr: Any = None  # loaded at the first page that needs it

    def page_reader(self, *, full: bool) -> Callable[[int], PdfPage]:
        return self._read_full if full else self._read_text

    def close(self) -> None:
        self._doc.close()

    def _read_text(self, number: int) -> PdfPage:
        page = self._doc[number]
        try:
            return PdfPage(_text_layer(page), full=False)
        finally:
            page.close()

    def _read_full(self, number: int) -> PdfPage:
        page = self._doc[number]
        try:
            text = _text_layer(page)
            if text.strip() and not _has_pictures(page):
                return PdfPage(text, full=True)
            try:
                return PdfPage(self._with_ocr(page, text), full=True)
            except Exception as e:
                return PdfPage(text, full=False, error=f"{type(e).__name__}: {e}"[:300])
        finally:
            page.close()

    def _with_ocr(self, page: pypdfium2.PdfPage, text: str) -> str:
        """*page*'s text with what OCR finds: the whole page when its text layer
        *text* is blank, else what its images show, after a marker. Changes how
        *page* draws."""
        if self._ocr is None:
            self._ocr = ocr_model()
        if not text.strip():
            return _ocr_page(self._ocr, page)
        _hide_text(page)
        found = _ocr_page(self._ocr, page).strip()
        return f"{text}\n\n{_PICTURES_MARKER}\n{found}" if found else text


def _text_layer(page: pypdfium2.PdfPage) -> str:
    """*page*'s text: its glyphs in PDFium's reading order, with what ``_separator``
    decides between each two."""
    textpage = page.get_textpage()
    try:
        parts: list[str] = []
        previous: _Glyph | None = None
        for text, glyph, pdfium_break in _glyphs(textpage, page.get_bbox()):
            if previous is not None:
                parts.append(_separator(previous, glyph, pdfium_break))
            parts.append(text)
            previous = glyph
        return "".join(parts)
    finally:
        textpage.close()


class _Glyph(NamedTuple):
    baseline: float
    size: float  # its em on the page
    left: float  # where it starts
    upright: bool  # it reads left to right
    joins: bool  # the hyphen of a word PDFium joined across a line break


# Of the larger glyph's size. The glyphs of a line share a baseline; a raised footnote
# mark sits a quarter to half that size above it.
_BASELINE_SHIFT = 0.2


def _separator(previous: _Glyph, glyph: _Glyph, pdfium_break: str) -> str:
    """What goes between two glyphs: PDFium's own break (``""``, ``" "`` or ``"\\n"``),
    unless where the glyphs sit on the page says otherwise. Rotated text, such as a
    chart's vertical axis, keeps PDFium's breaks."""
    if not (previous.upright and glyph.upright):
        return pdfium_break
    if pdfium_break == "\n" and _same_line(previous, glyph):
        # PDFium ends the line at a footnote mark raised above a table row: the row's
        # values carry on.
        return " "
    if pdfium_break or previous.joins:
        return pdfium_break
    # PDFium puts nothing between a raised mark and a number it touches, so "2026" with
    # footnote 60 would read as one number, 202660.
    return " " if _shifted(previous, glyph) else ""


def _shifted(previous: _Glyph, glyph: _Glyph) -> bool:
    """Whether the two glyphs sit on different baselines."""
    shift = abs(previous.baseline - glyph.baseline)
    return shift > _BASELINE_SHIFT * max(previous.size, glyph.size)


def _same_line(previous: _Glyph, glyph: _Glyph) -> bool:
    """Whether *glyph* carries on *previous*'s line to the right: each glyph's band, from
    a quarter of its size below its baseline to three quarters above, overlaps the
    other's by half the smaller one."""
    overlap = min(
        previous.baseline + 0.75 * previous.size, glyph.baseline + 0.75 * glyph.size
    ) - max(previous.baseline - 0.25 * previous.size, glyph.baseline - 0.25 * glyph.size)
    return overlap >= min(previous.size, glyph.size) / 2 and glyph.left > previous.left


def _glyphs(
    textpage: pypdfium2.PdfTextPage, page_box: Sequence[float]
) -> Iterator[tuple[str, _Glyph, str]]:
    """Each glyph *textpage* draws on the page, in PDFium's order: the text it writes,
    the glyph, and the break PDFium put since the glyph before (``""``, ``" "`` or
    ``"\\n"``)."""
    pdfium_break = ""
    for index, char in _characters(textpage):
        if char.isspace():
            pdfium_break = "\n" if char in "\r\n" or pdfium_break == "\n" else " "
        elif not _overlaps(textpage.get_charbox(index), page_box):
            pdfium_break = "\n"  # off the page, as PDFium's own bounded text treats it
        else:
            glyph = _glyph(textpage, index, char)
            yield "-" if glyph.joins else char, glyph, pdfium_break
            pdfium_break = ""


def _characters(textpage: pypdfium2.PdfTextPage) -> Iterator[tuple[int, str]]:
    """*textpage*'s characters with their indices. PDFium gives a character beyond the
    BMP as two UTF-16 halves; they are joined, under the second's index."""
    high = 0
    for index in range(textpage.count_chars()):
        code = pdfium_c.FPDFText_GetUnicode(textpage.raw, index)
        if 0xD800 <= code < 0xDC00:
            high = code
            continue
        if 0xDC00 <= code < 0xE000:
            code = 0x10000 + ((high - 0xD800) << 10) + (code - 0xDC00) if high else 0
        high = 0
        if 0 < code <= 0x10FFFF:
            yield index, chr(code)


_JOINED_HYPHEN = "\x02"  # how PDFium writes a hyphen it joined across a line break


def _glyph(textpage: pypdfium2.PdfTextPage, index: int, char: str) -> _Glyph:
    """Where, how large and which way PDFium draws *char*, the character at *index*."""
    raw = textpage.raw
    left = textpage.get_charbox(index, loose=True)[0]
    x, y = ctypes.c_double(), ctypes.c_double()
    pdfium_c.FPDFText_GetCharOrigin(raw, index, x, y)
    matrix = pdfium_c.FS_MATRIX()
    pdfium_c.FPDFText_GetMatrix(raw, index, matrix)
    return _Glyph(
        baseline=y.value,
        # The font size as set, scaled onto the page: a 1-point font drawn twelve
        # times larger is 12 points.
        size=pdfium_c.FPDFText_GetFontSize(raw, index) * math.hypot(matrix.c, matrix.d),
        left=left,
        upright=_upright(pdfium_c.FPDFText_GetCharAngle(raw, index)),
        joins=char == _JOINED_HYPHEN,
    )


def _upright(angle: float) -> bool:
    """Whether a glyph PDFium gives *angle* (radians in [0, 2π), or -1) reads left to
    right."""
    return 0 <= angle < 0.01 or angle > 2 * math.pi - 0.01


def _overlaps(box: Sequence[float], bounds: Sequence[float]) -> bool:
    """Whether *box* and *bounds*, each (left, bottom, right, top), share an area."""
    return min(box[2], bounds[2]) > max(box[0], bounds[0]) and min(box[3], bounds[3]) > max(
        box[1], bounds[1]
    )


def _has_pictures(page: pypdfium2.PdfPage) -> bool:
    """Whether *page* has an image of at least ``_PICTURE_SHARE`` of it and no OCR
    layer: invisible text is a scan's own OCR, which reading its image would repeat."""
    invisible = pdfium_c.FPDF_TEXTRENDERMODE_INVISIBLE
    for obj in page.get_objects(filter=[pdfium_c.FPDF_PAGEOBJ_TEXT], max_depth=0):
        if pdfium_c.FPDFTextObj_GetTextRenderMode(obj.raw) == invisible:
            return False
    return _largest_image_share(page) >= _PICTURE_SHARE


def _largest_image_share(page: pypdfium2.PdfPage) -> float:
    """The share of *page* its largest image covers."""
    width, height = page.get_size()
    largest = 0.0
    for image in page.get_objects(filter=[pdfium_c.FPDF_PAGEOBJ_IMAGE]):
        left, bottom, right, top = image.get_bounds()
        covered = max(0.0, min(right, width) - max(left, 0)) * max(
            0.0, min(top, height) - max(bottom, 0)
        )
        largest = max(largest, covered / (width * height))
    return largest


def _hide_text(page: pypdfium2.PdfPage) -> None:
    """Stop *page* drawing its text where its text layer holds characters, inside forms
    too, so a render shows only what that layer lacks: pictures, and glyphs that map
    to no characters. By place, not by object: PDFium gives a copy of text drawn twice
    no characters. Text that clips keeps its clip. Lasts until the page closes."""
    textpage = page.get_textpage()
    try:
        # to_page[n]: from the coordinates of objects n forms deep to the page's.
        to_page = [pypdfium2.PdfMatrix()]
        for obj in page.get_objects():
            del to_page[obj.level + 1 :]
            if obj.type == pdfium_c.FPDF_PAGEOBJ_FORM:
                to_page.append(obj.get_matrix().multiply(to_page[obj.level]))
            elif obj.type == pdfium_c.FPDF_PAGEOBJ_TEXT:
                mode = pdfium_c.FPDFTextObj_GetTextRenderMode(obj.raw)
                bounds = to_page[obj.level].on_rect(*obj.get_bounds())
                if mode in _DRAWN and textpage.get_text_bounded(*bounds).strip():
                    pdfium_c.FPDFTextObj_SetTextRenderMode(obj.raw, _DRAWN[mode])
    finally:
        textpage.close()


# Each render mode that draws text, and the one that draws nothing but keeps its clip.
_DRAWN = {
    pdfium_c.FPDF_TEXTRENDERMODE_FILL: pdfium_c.FPDF_TEXTRENDERMODE_INVISIBLE,
    pdfium_c.FPDF_TEXTRENDERMODE_STROKE: pdfium_c.FPDF_TEXTRENDERMODE_INVISIBLE,
    pdfium_c.FPDF_TEXTRENDERMODE_FILL_STROKE: pdfium_c.FPDF_TEXTRENDERMODE_INVISIBLE,
    pdfium_c.FPDF_TEXTRENDERMODE_FILL_CLIP: pdfium_c.FPDF_TEXTRENDERMODE_CLIP,
    pdfium_c.FPDF_TEXTRENDERMODE_STROKE_CLIP: pdfium_c.FPDF_TEXTRENDERMODE_CLIP,
    pdfium_c.FPDF_TEXTRENDERMODE_FILL_STROKE_CLIP: pdfium_c.FPDF_TEXTRENDERMODE_CLIP,
}


def ocr_model() -> Any:
    """RapidOCR, loaded quietly: it otherwise writes each model load, and a warning
    per text-free image, to stderr. ``Any``: its call is typed as a union of every
    pipeline stage's output."""
    from rapidocr import RapidOCR

    return RapidOCR(params={"Global.log_level": "error"})


def _ocr_page(model: Any, page: pypdfium2.PdfPage) -> str:
    """The text OCR finds on *page*, a row of it to a line; ``""`` when none."""
    scale = min(_OCR_DPI / 72, _OCR_MAX_SIDE_PX / max(page.get_size()))
    image = page.render(scale=scale).to_pil()
    # Near-white throughout: nothing to read, and detection would spend seconds on it.
    if image.convert("L").getextrema()[0] >= _BLANK_LEVEL:
        return ""
    result = model(image)
    if not result.txts:
        return ""
    return _rows(result.boxes, result.txts)


@dataclass
class _Row:
    height: float
    middles: list[float]
    cells: list[tuple[float, str]]  # (left edge, text)

    @property
    def middle(self) -> float:
        return sum(self.middles) / len(self.middles)


def _rows(boxes: Any, texts: Sequence[str]) -> str:
    """OCR's text *boxes* (each four corners) as lines, so a table row stays on one.

    Taken by height on the page, a box joins the row before it when its middle is
    within half a box's height of that row's mean middle: the mean, not the first
    box's, holds a skewed scan's row together. A row reads left to right.
    """
    cells = []
    for box, text in zip(boxes, texts, strict=True):
        top, bottom = float(box[:, 1].min()), float(box[:, 1].max())
        cells.append(((top + bottom) / 2, bottom - top, float(box[:, 0].min()), text))
    rows: list[_Row] = []
    for middle, height, left, text in sorted(cells):
        if rows and abs(middle - rows[-1].middle) < min(height, rows[-1].height) / 2:
            rows[-1].middles.append(middle)
            rows[-1].cells.append((left, text))
        else:
            rows.append(_Row(height, [middle], [(left, text)]))
    return "\n".join(" ".join(text for _, text in sorted(row.cells)) for row in rows)

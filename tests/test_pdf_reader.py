"""The PDF reader: the worker's page loop, and PDFium read in this process."""

from __future__ import annotations

import io
import json
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pypdfium2
import pypdfium2.raw as pdfium_c
import pytest
from PIL import Image

from printer.support import pdf_reader
from printer.support.document_worker import _read_pdf
from printer.support.pdf_reader import PdfiumReader, PdfPage, PdfReader
from tests.pdf_fixtures import image_pdf, joined_pdf, stream_pdf, text_and_image_pdf, text_pdf

_PICTURES = "\n\n[Text read by OCR from this page's images:]\n"


class _Pages(PdfReader):
    """A reader of *texts* that notes, before each read, what the worker had
    written to *results*."""

    marker = "[{pages} marked.]"

    def __init__(self, name: str, texts: list[str], results: io.StringIO, seen: list[str]) -> None:
        if name != "document.pdf":
            raise FileNotFoundError("no such file")
        self.page_count = len(texts)
        self._texts, self._results, self._seen = texts, results, seen

    def page_reader(self, *, full: bool) -> Callable[[int], PdfPage]:
        def read(number: int) -> PdfPage:
            self._seen.append(self._results.getvalue())
            if self._texts[number] == "boom":
                raise RuntimeError("bad page")
            return PdfPage(self._texts[number], full=full)

        return read

    def close(self) -> None:
        pass


def _records(
    texts: list[str],
    *,
    name: str = "document.pdf",
    start: int = 0,
    budget: int = 100_000,
    seen: list[str] | None = None,
) -> list[dict[str, Any]]:
    """What the worker writes reading *texts* in full."""
    results = io.StringIO()
    reader = partial(_Pages, texts=texts, results=results, seen=[] if seen is None else seen)
    _read_pdf(results, name, reader, full=True, start=start, budget=budget)
    return [
        {k: v for k, v in json.loads(line).items() if k != "seconds"}
        for line in results.getvalue().splitlines()
    ]


class TestWorkerPageLoop:
    def test_writes_the_page_count_and_marker_then_each_page(self) -> None:
        assert _records(["One", "Two"]) == [
            {"page_count": 2, "marker": "[{pages} marked.]"},
            {"page": 0, "text": "One", "full": True, "error": None},
            {"page": 1, "text": "Two", "full": True, "error": None},
        ]

    def test_each_page_is_written_before_the_next_is_read(self) -> None:
        """Finished pages survive a deadline kill only because each is flushed as it
        completes."""
        seen: list[str] = []

        _records(["One", "Two"], seen=seen)

        assert '"text": "One"' not in seen[0]
        assert '"text": "One"' in seen[1]

    def test_starts_at_start_and_stops_once_the_pages_reach_the_budget(self) -> None:
        records = _records(["a" * 10, "b" * 10, "c" * 10, "d" * 10], start=1, budget=15)

        assert [r["page"] for r in records[1:]] == [1, 2]

    def test_an_unopenable_file_is_fatal(self) -> None:
        assert _records(["One"], name="missing.pdf") == [
            {"fatal": "FileNotFoundError: no such file"}
        ]

    def test_a_page_that_raises_is_fatal(self) -> None:
        assert _records(["One", "boom", "Three"])[2:] == [{"fatal": "RuntimeError: bad page"}]


@pytest.fixture
def read(tmp_path: Path) -> Callable[..., list[PdfPage]]:
    """Reads a PDF's bytes with ``PdfiumReader``, in full unless ``full=False``."""

    def read_pages(body: bytes, *, full: bool = True) -> list[PdfPage]:
        (tmp_path / "document.pdf").write_bytes(body)
        with PdfiumReader(str(tmp_path / "document.pdf")) as reader:
            page = reader.page_reader(full=full)
            return [page(n) for n in range(reader.page_count)]

    return read_pages


class TestPdfiumReader:
    def test_text_layers_read_with_plain_newlines(self, read: Callable[..., list[PdfPage]]) -> None:
        body = text_pdf("Revenue by segment\nCloud 30.1", "Second page.")

        assert read(body) == [
            PdfPage("Revenue by segment\nCloud 30.1", full=True),
            PdfPage("Second page.", full=True),
        ]

    def test_the_text_read_marks_every_page(self, read: Callable[..., list[PdfPage]]) -> None:
        assert read(text_pdf("Only page."), full=False) == [PdfPage("Only page.", full=False)]

    def test_its_marker_names_the_pages_and_what_their_text_leaves_out(self) -> None:
        assert PdfiumReader.marker.format(pages="Pages 3\u20137") == (
            "[Pages 3\u20137 below: text layer only \u2014 text in scans and images not read.]"
        )

    def test_a_hyphen_pdfium_joined_across_lines_reads_as_a_hyphen(
        self, read: Callable[..., list[PdfPage]]
    ) -> None:
        body = stream_pdf(
            "BT /F1 10 Tf 12 TL 72 720 Td (English-to-German transduc-) Tj T* (tion models) Tj ET"
        )

        assert read(body) == [PdfPage("English-to-German transduc-tion models", full=True)]

    def test_a_superscript_mark_stays_apart_from_the_numbers_beside_it(
        self, read: Callable[..., list[PdfPage]]
    ) -> None:
        """PDFium's text puts nothing between a raised footnote mark and the
        number it touches, which would read as one number."""
        body = stream_pdf(
            "BT /F1 10 Tf 72 720 Td (Insured Unemployment Rate \\(NSA\\)) Tj"
            " /F1 6 Tf 4 Ts (2) Tj /F1 10 Tf 0 Ts (1.1%) Tj ET"
            " BT /F1 12 Tf 72 690 Td (Filed March 2026) Tj"
            " /F1 8 Tf 4.5 Ts (60) Tj /F1 12 Tf 0 Ts ( and July) Tj ET"
        )

        assert read(body)[0].text == (
            "Insured Unemployment Rate (NSA) 2 1.1%\nFiled March 2026 60 and July"
        )

    def test_a_footnote_marks_line_break_leaves_its_row_on_one_line(
        self, read: Callable[..., list[PdfPage]]
    ) -> None:
        """PDFium breaks the line at a raised mark; the values after it are still the
        row's."""
        body = stream_pdf(
            "BT /F1 10 Tf 1 0 0 1 50 409 Tm (Extended Benefits) Tj ET"
            " BT /F1 6 Tf 1 0 0 1 133 413 Tm (3) Tj ET"
            " BT /F1 10 Tf 1 0 0 1 306 409 Tm (5) Tj ET"
            " BT /F1 10 Tf 1 0 0 1 387 409 Tm (13) Tj ET"
            " BT /F1 10 Tf 1 0 0 1 50 397 Tm (State Additional Benefits) Tj ET"
        )

        assert read(body)[0].text == "Extended Benefits 3 5 13\nState Additional Benefits"

    def test_a_mark_reads_apart_in_a_font_that_declares_a_tall_box(
        self, read: Callable[..., list[PdfPage]]
    ) -> None:
        """A mark raised a quarter of the text's size, measured against the glyphs, not
        the box the font declares."""
        body = stream_pdf(
            "BT /F1 10 Tf 72 720 Td (Rate) Tj /F1 6 Tf 2.7 Ts (2) Tj /F1 10 Tf 0 Ts ( 1.1%) Tj ET"
            " BT /F1 10 Tf 72 690 Td (March 2026) Tj"
            " /F1 6 Tf 2.7 Ts (60) Tj /F1 10 Tf 0 Ts ( and July) Tj ET",
            tall_font=True,
        )

        assert read(body)[0].text == "Rate 2 1.1%\nMarch 2026 60 and July"

    def test_characters_beyond_the_basic_plane_read_whole(
        self, read: Callable[..., list[PdfPage]]
    ) -> None:
        """PDFium gives each in two halves, as UTF-16 writes it: an equation's
        variable in Mathematical Italic, or an emoji."""
        body = stream_pdf(
            "BT /F1 12 Tf 72 700 Td (A2AB) Tj ET", to_unicode={"A": "\U0001d465", "B": "\U0001f4c8"}
        )

        assert read(body)[0].text == "\U0001d4652\U0001d465\U0001f4c8"

    def test_a_table_of_figures_reads_its_values_with_their_marks(self) -> None:
        """DOL weekly claims, 2026-12-10 release, page 6 (a US government work): the Nov 28
        row reads with its periods and commas."""
        fixture = Path(__file__).parent / "fixtures" / "dol_claims_2026-12-10_p6.pdf"

        with PdfiumReader(str(fixture)) as reader:
            [page] = [reader.page_reader(full=True)(n) for n in range(reader.page_count)]

        assert "November 28, 2026 181 -10 194.00 1,661 -51 1,712.75 1.1\n" in page.text

    def test_rotated_text_reads_as_words(self, read: Callable[..., list[PdfPage]]) -> None:
        """Each glyph of a chart's vertical axis label sits on its own baseline."""
        body = stream_pdf("BT /F1 10 Tf 0 1 -1 0 60 300 Tm (Revenue in millions) Tj ET")

        assert read(body)[0].text == "Revenue in millions"

    def test_a_scanned_page_is_read_by_ocr(self, read: Callable[..., list[PdfPage]]) -> None:
        cover, scan = read(
            joined_pdf(text_pdf("Typed cover page."), image_pdf("QUARTERLY REVENUE"))
        )

        assert cover == PdfPage("Typed cover page.", full=True)
        assert scan == PdfPage("QUARTERLY REVENUE", full=True)

    def test_the_text_read_leaves_a_scan_empty(self, read: Callable[..., list[PdfPage]]) -> None:
        assert read(image_pdf("QUARTERLY REVENUE"), full=False) == [PdfPage("", full=False)]

    @pytest.mark.parametrize("in_form", [False, True], ids=["on the page", "in a form"])
    def test_a_sizeable_pictures_text_follows_the_text_layer(
        self, read: Callable[..., list[PdfPage]], in_form: bool
    ) -> None:
        body = text_and_image_pdf(
            "Quarterly report text.", "REVENUE 42", share=0.3, in_form=in_form
        )

        [page] = read(body)

        layer, marker, pictures = page.text.partition(_PICTURES)
        assert (layer, marker, page.full) == ("Quarterly report text.", _PICTURES, True)
        # OCR reads the picture alone, not the text layer again.
        assert "REVENUE 42" in pictures
        assert "Quarterly" not in pictures

    def test_only_text_the_text_layer_holds_is_hidden_from_ocr(self) -> None:
        """Glyphs that map to no characters, as a chart's labels can, are left for
        OCR to read."""
        doc = pypdfium2.PdfDocument(
            stream_pdf(
                "BT /F1 24 Tf 72 600 Td (\\000\\000) Tj ET BT /F1 12 Tf 72 720 Td (Mapped) Tj ET",
                in_form=True,
            )
        )
        page = doc[0]

        pdf_reader._hide_text(page)

        modes = [
            pdfium_c.FPDFTextObj_GetTextRenderMode(obj.raw)
            for obj in page.get_objects(filter=[pdfium_c.FPDF_PAGEOBJ_TEXT])
        ]
        assert modes == [pdfium_c.FPDF_TEXTRENDERMODE_FILL, pdfium_c.FPDF_TEXTRENDERMODE_INVISIBLE]

    def test_a_page_with_only_small_pictures_is_not_ocrd(
        self, read: Callable[..., list[PdfPage]]
    ) -> None:
        body = text_and_image_pdf("Quarterly report text.", "LOGO", share=0.01)

        with patch.object(pdf_reader, "_ocr_page") as ocr:
            assert read(body) == [PdfPage("Quarterly report text.", full=True)]
        ocr.assert_not_called()

    def test_a_scan_with_its_own_ocr_layer_is_not_read_again(
        self, read: Callable[..., list[PdfPage]]
    ) -> None:
        body = text_and_image_pdf("Scanned words.", "Scanned words.", share=0.9, invisible=True)

        with patch.object(pdf_reader, "_ocr_page") as ocr:
            assert read(body) == [PdfPage("Scanned words.", full=True)]
        ocr.assert_not_called()

    def test_the_text_read_reads_no_pictures(self, read: Callable[..., list[PdfPage]]) -> None:
        body = text_and_image_pdf("Quarterly report text.", "CHART", share=0.3)

        with patch.object(pdf_reader, "_ocr_page") as ocr:
            assert read(body, full=False) == [PdfPage("Quarterly report text.", full=False)]
        ocr.assert_not_called()

    def test_a_failed_picture_ocr_keeps_the_text_layer(
        self, read: Callable[..., list[PdfPage]]
    ) -> None:
        body = text_and_image_pdf("Quarterly report text.", "CHART", share=0.3)

        with patch.object(pdf_reader, "_ocr_page", side_effect=RuntimeError("out of memory")):
            assert read(body) == [
                PdfPage("Quarterly report text.", full=False, error="RuntimeError: out of memory")
            ]

    def test_a_scan_whose_ocr_model_cant_load_is_left_empty_alone(
        self, read: Callable[..., list[PdfPage]]
    ) -> None:
        body = joined_pdf(image_pdf("SCANNED"), text_pdf("Typed page."))

        with patch("rapidocr.RapidOCR", side_effect=ImportError("no onnxruntime")):
            assert read(body) == [
                PdfPage("", full=False, error="ImportError: no onnxruntime"),
                PdfPage("Typed page.", full=True),
            ]

    @pytest.mark.parametrize(
        ("size", "scale"), [((612, 792), 150 / 72), ((14_400, 7_200), 2000 / 14_400)]
    )
    def test_ocr_renders_at_150_dpi_up_to_what_rapidocr_reads(
        self, size: tuple[int, int], scale: float
    ) -> None:
        page = MagicMock()
        page.get_size.return_value = size
        page.render.return_value.to_pil.return_value = Image.new("L", (8, 8), 0)
        model = MagicMock()
        model.return_value.txts = ()

        assert pdf_reader._ocr_page(model, page) == ""
        assert page.render.call_args.kwargs["scale"] == pytest.approx(scale)

    def test_a_blank_render_skips_ocr(self) -> None:
        page = MagicMock()
        page.get_size.return_value = (612, 792)
        page.render.return_value.to_pil.return_value = Image.new("RGB", (8, 8), (252, 252, 252))
        model = MagicMock()

        assert pdf_reader._ocr_page(model, page) == ""
        model.assert_not_called()

    def test_largest_image_share(self) -> None:
        doc = pypdfium2.PdfDocument(text_and_image_pdf("Text.", "CHART", share=0.25))

        assert pdf_reader._largest_image_share(doc[0]) == pytest.approx(0.25, abs=0.005)

    def test_an_unreadable_pdf_names_no_path(self, tmp_path: Path) -> None:
        (tmp_path / "document.pdf").write_bytes(b"not a pdf at all")

        with pytest.raises(pypdfium2.PdfiumError) as raised:
            PdfiumReader(str(tmp_path / "document.pdf"))

        assert str(raised.value) == "Failed to load document (PDFium: Data format error)."


def _box(left: float, top: float, width: float = 60, height: float = 20) -> list[list[float]]:
    return [[left, top], [left + width, top], [left + width, top + height], [left, top + height]]


class TestOcrRows:
    def test_a_rows_boxes_join_left_to_right_and_rows_read_top_down(self) -> None:
        boxes = np.array([_box(300, 52), _box(20, 50), _box(20, 90), _box(160, 51)])

        text = pdf_reader._rows(boxes, ["8,679", "Loans", "Total", "+ 587"])

        assert text == "Loans + 587 8,679\nTotal"

    def test_a_skewed_row_holds_together(self) -> None:
        """A row whose last box sits more than half a line below its first, as on a
        tilted scan."""
        row = [_box(20 + 150 * n, 100 + 3 * n) for n in range(5)]
        next_row = [_box(20 + 150 * n, 130 + 3 * n) for n in range(5)]

        text = pdf_reader._rows(np.array(row + next_row), [*"abcde", *"vwxyz"])

        assert text == "a b c d e\nv w x y z"

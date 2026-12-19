"""Tests for the local OCR engine, which reads images in the document worker."""

from __future__ import annotations

import io
import textwrap
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest
from PIL import Image, ImageDraw, ImageFont
from rapidocr import RapidOCR

from printer.support.documents import DocumentConverter
from printer.support.ocr import OcrEngine, OcrUnavailableError
from tests.helpers import make_settings
from tests.pdf_fixtures import image_png

_POST = (
    "The Tariffs on all imports from countries that refuse to open their markets will "
    "rise to 25% on March 1st. Our great American workers and farmers deserve a level "
    "playing field. THANK YOU!"
)


def _engine(**kwargs: Any) -> OcrEngine:
    return OcrEngine(DocumentConverter(make_settings()), **kwargs)


def _screenshot(*, dark: bool) -> bytes:
    """A PNG shaped like a Truth Social post screenshot: name, handle, body, counts."""
    ink, paper = ((237, 237, 242), (20, 23, 31)) if dark else ((26, 26, 26), (255, 255, 255))
    image = Image.new("RGB", (1200, 660), paper)
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default
    draw.text((48, 52), "Donald J. Trump", fill=ink, font=font(34))
    draw.text((48, 96), "@realDonaldTrump", fill=(115, 120, 128), font=font(24))
    body = "\n".join(textwrap.wrap(_POST, 68))
    draw.multiline_text((48, 160), body, fill=ink, font=font(30), spacing=12)
    draw.text((48, 590), "12.4k ReTruths    48.1k Likes", fill=ink, font=font(22))
    png = io.BytesIO()
    image.save(png, "PNG")
    return png.getvalue()


def _encoded(png: bytes, image_format: str) -> bytes:
    if image_format == "PNG":
        return png
    out = io.BytesIO()
    Image.open(io.BytesIO(png)).convert("RGB").save(out, image_format, quality=85)
    return out.getvalue()


@pytest.fixture(scope="module")
def in_process_model() -> Any:
    """RapidOCR as the server used to run it."""
    return RapidOCR(params={"Global.log_level": "error"})


class TestCache:
    def test_get_put_roundtrip(self) -> None:
        eng = _engine()
        assert eng.cache_get("u") is None
        eng.cache_put("u", "marker")
        assert eng.cache_get("u") == "marker"

    def test_fifo_eviction(self) -> None:
        eng = _engine(cache_max=2)
        eng.cache_put("a", "1")
        eng.cache_put("b", "2")
        eng.cache_put("c", "3")  # evicts "a"
        assert eng.cache_get("a") is None
        assert eng.cache_get("b") == "2"
        assert eng.cache_get("c") == "3"


class TestWorkerTranscription:
    """Runs the real worker process."""

    async def test_reads_an_image(self) -> None:
        assert await _engine().transcribe(image_png("Tariffs on all imports")) == (
            "Tariffs on all imports"
        )

    @pytest.mark.parametrize("image_format", ["PNG", "JPEG", "WEBP"])
    @pytest.mark.parametrize("dark", [False, True], ids=["light", "dark"])
    async def test_matches_rapidocr_run_in_process(
        self, in_process_model: Any, image_format: str, dark: bool
    ) -> None:
        """The worker returns exactly what the server's own RapidOCR call used to."""
        body = _encoded(_screenshot(dark=dark), image_format)
        in_process = "\n".join(in_process_model(body).txts or ()).strip()

        text = await _engine().transcribe(body)

        assert text == in_process
        assert "@realDonaldTrump" in text
        assert "March" in text

    async def test_text_free_image_reads_empty(self) -> None:
        blank = io.BytesIO()
        Image.new("RGB", (640, 480), (40, 90, 160)).save(blank, "JPEG")

        assert await _engine().transcribe(blank.getvalue()) == ""


class TestModelLoad:
    async def test_load_failure_raises_and_is_sticky(self) -> None:
        documents = Mock(spec=DocumentConverter)
        documents.image = AsyncMock(side_effect=OcrUnavailableError("no model"))
        eng = OcrEngine(documents)

        with pytest.raises(OcrUnavailableError):
            await eng.transcribe(b"img")
        # Sticky: a second call starts no worker that would fail the same way.
        with pytest.raises(OcrUnavailableError):
            await eng.transcribe(b"img")
        documents.image.assert_awaited_once()

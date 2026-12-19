"""Local image OCR via RapidOCR (ONNX).

Recovers text baked into images — e.g. the caption text on Truth Social
image-only posts — into plain text the agent and the text-only watcher can
read. Runs entirely locally (no model API call), consistent with the fastembed
relevance gate. Images are decoded and read only in the document worker
(support/document_worker.py says why), through the injected converter.

Instantiate once and inject (constructor injection, no module-level state). A
failed model load is sticky for the engine's lifetime and raised as
:class:`OcrUnavailableError`, so callers surface it explicitly rather than
silently treating an image as text-free. A bounded cache memoizes per-image
results so shared consumers don't re-OCR the same image.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import structlog

from printer.support.utils import error_text

if TYPE_CHECKING:
    from printer.support.documents import DocumentConverter

logger = structlog.get_logger().bind(component="ocr")

# One image, including any wait for the worker's slot behind a plain PDF pass or an
# Office file; a cold worker's model load and a dense screenshot take a few seconds.
_TIMEOUT_S = 60.0


class OcrUnavailableError(RuntimeError):
    """The OCR model could not be loaded (missing dep, corrupt model, etc.)."""


class OcrEngine:
    """Image-to-text in the document worker, with a result cache. Construct once and inject."""

    def __init__(self, documents: DocumentConverter, *, cache_max: int = 512) -> None:
        self._documents = documents
        # Sticky: a worker that couldn't load the model fails the same way every time.
        self._load_failed = False
        # Bounded FIFO cache of caller-supplied key → result, so the shared
        # stream and the on-demand tool never re-OCR the same image.
        self._cache: dict[str, str] = {}
        self._cache_max = cache_max

    def cache_get(self, key: str) -> str | None:
        return self._cache.get(key)

    def cache_put(self, key: str, value: str) -> None:
        if len(self._cache) >= self._cache_max:
            self._cache.pop(next(iter(self._cache)))
        self._cache[key] = value

    async def transcribe(self, image_bytes: bytes) -> str:
        """Extract text from image bytes, newline-joined. ``""`` when none found.

        Raises :class:`OcrUnavailableError` if the model can't load, or ToolError
        when the image can't be read in time — callers turn these into an explicit
        failure marker rather than a silent empty result.
        """
        if self._load_failed:
            raise OcrUnavailableError("OCR model previously failed to load")
        deadline = asyncio.get_running_loop().time() + _TIMEOUT_S
        try:
            return await self._documents.image(image_bytes, deadline=deadline)
        except OcrUnavailableError as e:
            self._load_failed = True
            logger.error("ocr_model_load_failed", error=error_text(e))
            raise

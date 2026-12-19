"""Printer — LLM-powered automated trading system."""

import os

# onnxruntime (the relevance gate, OCR, PDF layout, magika) uploads telemetry to
# Microsoft unless this is set before its first import. Every Printer process,
# the document worker included, imports this package first.
os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")

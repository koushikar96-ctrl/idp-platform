"""Configurable resource limits for document ingestion and rendering."""
from __future__ import annotations

import os


def _positive_limit(name: str, default: int) -> int:
    raw = os.getenv(name)
    try:
        value = int(raw) if raw else default
    except ValueError as exc:
        raise RuntimeError(f"{name} must be a positive integer") from exc
    if value <= 0:
        raise RuntimeError(f"{name} must be a positive integer")
    return value


MAX_UPLOAD_BYTES = _positive_limit("MAX_UPLOAD_BYTES", 100 * 1024 * 1024)
MAX_DOCUMENT_PAGES = _positive_limit("MAX_DOCUMENT_PAGES", 100)
MAX_IMAGE_PIXELS = _positive_limit("MAX_IMAGE_PIXELS", 40_000_000)
MAX_DOCUMENT_PIXELS = _positive_limit("MAX_DOCUMENT_PIXELS", 250_000_000)


class DocumentLimitError(ValueError):
    """Raised when a document exceeds a configured processing limit."""

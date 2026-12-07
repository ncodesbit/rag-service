"""Supported upload formats and how an upload is mapped to one."""

from __future__ import annotations

import enum
from pathlib import PurePath


class DocumentFormat(enum.StrEnum):
    TEXT = "text/plain"
    MARKDOWN = "text/markdown"
    PDF = "application/pdf"
    HTML = "text/html"


_BY_EXTENSION: dict[str, DocumentFormat] = {
    ".txt": DocumentFormat.TEXT,
    ".md": DocumentFormat.MARKDOWN,
    ".markdown": DocumentFormat.MARKDOWN,
    ".pdf": DocumentFormat.PDF,
    ".html": DocumentFormat.HTML,
    ".htm": DocumentFormat.HTML,
}

_BY_CONTENT_TYPE: dict[str, DocumentFormat] = {
    "text/plain": DocumentFormat.TEXT,
    "text/markdown": DocumentFormat.MARKDOWN,
    "text/x-markdown": DocumentFormat.MARKDOWN,
    "application/pdf": DocumentFormat.PDF,
    "text/html": DocumentFormat.HTML,
    "application/xhtml+xml": DocumentFormat.HTML,
}

SUPPORTED_EXTENSIONS = tuple(_BY_EXTENSION)


def detect_format(filename: str | None, content_type: str | None) -> DocumentFormat | None:
    """Resolve the format from the file extension, falling back to the declared content type.

    The extension wins because browsers and HTTP clients frequently send a generic
    `application/octet-stream` for markdown and other text files.
    """
    if filename:
        by_extension = _BY_EXTENSION.get(PurePath(filename).suffix.lower())
        if by_extension is not None:
            return by_extension
    if content_type:
        media_type = content_type.split(";", 1)[0].strip().lower()
        return _BY_CONTENT_TYPE.get(media_type)
    return None

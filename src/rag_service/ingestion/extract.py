"""Text extraction from uploaded bytes.

Every extractor returns text the chunker can consume: markdown keeps its headings, HTML is
converted to a light markdown (headings become `#` lines, block elements become paragraphs)
so heading paths survive, and PDF pages are joined as paragraphs.
"""

from __future__ import annotations

import io
import re
from typing import TYPE_CHECKING

from pypdf import PdfReader
from pypdf.errors import PdfReadError
from selectolax.lexbor import LexborHTMLParser

from rag_service.ingestion.formats import DocumentFormat

if TYPE_CHECKING:
    from selectolax.lexbor import LexborNode


class ExtractionError(Exception):
    """The document cannot be turned into text. Retrying will not help."""


def extract_text(data: bytes, fmt: DocumentFormat) -> str:
    match fmt:
        case DocumentFormat.TEXT | DocumentFormat.MARKDOWN:
            # Keep indentation: it is meaningful in markdown lists and code blocks.
            text = tidy_lines(decode_text(data))
        case DocumentFormat.PDF:
            text = collapse_whitespace(extract_pdf(data))
        case DocumentFormat.HTML:
            text = collapse_whitespace(extract_html(decode_text(data)))
    if not text:
        raise ExtractionError("No extractable text found in document")
    return text


def decode_text(data: bytes) -> str:
    """Decode as UTF-8 (BOM tolerated), falling back to Windows-1252 and then Latin-1."""
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1")  # total: every byte maps to a code point


def extract_pdf(data: bytes) -> str:
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise ExtractionError("PDF is password protected")
        pages = [page.extract_text() or "" for page in reader.pages]
    except PdfReadError as exc:
        raise ExtractionError(f"Could not read PDF: {exc}") from exc
    return "\n\n".join(page.strip() for page in pages if page.strip())


_SKIPPED_TAGS = frozenset(
    {"script", "style", "noscript", "template", "svg", "head", "iframe", "object", "-comment"}
)
_HEADING_LEVELS = {f"h{level}": level for level in range(1, 7)}
_BLOCK_TAGS = frozenset(
    {
        "address", "article", "aside", "blockquote", "dd", "details", "div", "dl", "dt",
        "figcaption", "figure", "footer", "form", "header", "hr", "li", "main", "nav", "ol",
        "p", "pre", "section", "summary", "table", "tbody", "td", "tfoot", "th", "thead",
        "tr", "ul",
    }
)  # fmt: skip
_MAX_DEPTH = 256


def extract_html(markup: str) -> str:
    tree = LexborHTMLParser(markup)
    root = tree.body or tree.root
    if root is None:
        return ""
    parts: list[str] = []
    _render(root, parts, depth=0)
    return "".join(parts)


def _render(node: LexborNode, out: list[str], depth: int) -> None:
    for child in node.iter(include_text=True):
        tag = child.tag or ""
        if tag == "-text":
            out.append(child.text(deep=False))
        elif tag in _SKIPPED_TAGS:
            continue
        elif tag in _HEADING_LEVELS:
            title = " ".join(child.text(deep=True, separator=" ").split())
            if title:
                out.append(f"\n\n{'#' * _HEADING_LEVELS[tag]} {title}\n\n")
        elif tag == "br":
            out.append("\n")
        elif depth >= _MAX_DEPTH:
            # Pathologically nested markup: keep the text, drop the structure.
            out.append(" " + child.text(deep=True, separator=" ") + " ")
        elif tag in _BLOCK_TAGS:
            out.append("\n\n")
            _render(child, out, depth + 1)
            out.append("\n\n")
        else:
            _render(child, out, depth + 1)


_INLINE_SPACE = re.compile(r"[ \t\f\v\u00a0]+")
_MANY_NEWLINES = re.compile(r"\n{3,}")


def tidy_lines(text: str) -> str:
    """Normalise line endings, drop NUL bytes and trailing spaces, squeeze blank-line runs."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    lines = [line.rstrip() for line in text.split("\n")]
    return _MANY_NEWLINES.sub("\n\n", "\n".join(lines)).strip()


def collapse_whitespace(text: str) -> str:
    """`tidy_lines`, plus collapsing runs of inline whitespace and leading indentation."""
    text = tidy_lines(text)
    return tidy_lines("\n".join(_INLINE_SPACE.sub(" ", line).strip() for line in text.split("\n")))

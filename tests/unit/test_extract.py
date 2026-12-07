from __future__ import annotations

import io

import pytest
from pypdf import PdfWriter

from rag_service.ingestion.extract import (
    ExtractionError,
    decode_text,
    extract_html,
    extract_text,
)
from rag_service.ingestion.formats import DocumentFormat, detect_format
from tests.factories import make_pdf


@pytest.mark.parametrize(
    ("filename", "content_type", "expected"),
    [
        ("notes.md", "application/octet-stream", DocumentFormat.MARKDOWN),
        ("NOTES.MARKDOWN", None, DocumentFormat.MARKDOWN),
        ("paper.pdf", None, DocumentFormat.PDF),
        ("page.htm", None, DocumentFormat.HTML),
        ("readme", "text/plain; charset=utf-8", DocumentFormat.TEXT),
        (None, "text/html", DocumentFormat.HTML),
        ("image.png", "image/png", None),
        ("archive.zip", None, None),
    ],
)
def test_detect_format(
    filename: str | None, content_type: str | None, expected: DocumentFormat | None
) -> None:
    assert detect_format(filename, content_type) == expected


def test_decode_text_handles_bom_and_legacy_encodings() -> None:
    assert decode_text("﻿hello".encode()) == "hello"
    assert decode_text("café".encode("cp1252")) == "café"
    assert decode_text(b"\x81\x8d\x8f") == "\x81\x8d\x8f"  # undefined in cp1252: latin-1


def test_markdown_keeps_indentation_and_normalises_line_endings() -> None:
    text = extract_text(
        b"# Title\r\n\r\n- item\r\n    - nested\r\n\r\n\r\n\r\nend   ", DocumentFormat.MARKDOWN
    )
    assert text == "# Title\n\n- item\n    - nested\n\nend"


def test_html_drops_scripts_and_styles_and_keeps_structure() -> None:
    html = """
    <html><head><title>ignored</title><style>p { color: red }</style></head>
    <body>
      <script>alert("x")</script>
      <h1>Guide <small>v2</small></h1>
      <p>First <b>bold</b> paragraph.</p>
      <h2>Install</h2>
      <ul><li>one</li><li>two</li></ul>
      <!-- a comment -->
      <noscript>enable js</noscript>
    </body></html>
    """
    text = extract_text(html.encode(), DocumentFormat.HTML)
    assert "alert" not in text
    assert "color" not in text
    assert "ignored" not in text
    assert "comment" not in text
    assert "enable js" not in text
    assert "# Guide v2" in text
    assert "First bold paragraph." in text
    assert "## Install" in text
    assert "one\n\ntwo" in text


def test_html_survives_pathological_nesting() -> None:
    html = "<div>" * 2000 + "deep text" + "</div>" * 2000
    assert "deep text" in extract_html(html)


def test_pdf_without_text_is_a_permanent_error() -> None:
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    buffer = io.BytesIO()
    writer.write(buffer)
    with pytest.raises(ExtractionError, match="No extractable text"):
        extract_text(buffer.getvalue(), DocumentFormat.PDF)


def test_corrupt_pdf_is_a_permanent_error() -> None:
    with pytest.raises(ExtractionError):
        extract_text(b"%PDF-1.7 definitely not a pdf", DocumentFormat.PDF)


def test_empty_text_is_an_error() -> None:
    with pytest.raises(ExtractionError):
        extract_text(b"  \n\n ", DocumentFormat.TEXT)


def test_pdf_text_is_extracted() -> None:
    text = extract_text(
        make_pdf(["Hybrid retrieval (BM25 + vectors)", "works well."]), DocumentFormat.PDF
    )
    assert "Hybrid retrieval (BM25 + vectors)" in text
    assert "works well." in text

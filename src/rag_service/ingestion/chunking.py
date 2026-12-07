"""Structure-aware, deterministic chunking.

Markdown is split into sections by ATX headings (`#`..`######`), tracking the heading path
("Install > Docker"). Fenced code blocks are kept intact and never parsed for headings.
Within a section, paragraphs are packed greedily up to `size` characters; a paragraph that is
too large on its own is split at sentence boundaries, then word boundaries, and only as a last
resort (a single "word" longer than `size`) at a fixed width. Consecutive chunks of the same
section overlap by roughly `overlap` characters, trimmed so the overlap starts on a word.

Chunks never span sections, so each chunk's heading is exact.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ChunkDraft:
    ordinal: int
    heading: str | None
    text: str


@dataclass(frozen=True, slots=True)
class _Section:
    heading: str | None
    paragraphs: tuple[str, ...]


HEADING_SEPARATOR = " > "

_ATX_HEADING = re.compile(r"^ {0,3}(#{1,6})(?:[ \t]+(.*?))?(?:[ \t]+#+)?[ \t]*$")
_FENCE_OPEN = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])[\"')\]]*\s+|\n+")
_WORD = re.compile(r"\S+\s*")


def chunk_text(
    text: str, *, markdown: bool, size: int = 1000, overlap: int = 150
) -> list[ChunkDraft]:
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("require size > 0 and 0 <= overlap < size")
    sections = parse_markdown_sections(text) if markdown else [_plain_section(text)]
    drafts: list[ChunkDraft] = []
    for section in sections:
        for body in _pack_section(section.paragraphs, size, overlap):
            drafts.append(ChunkDraft(ordinal=len(drafts), heading=section.heading, text=body))
    return drafts


def _plain_section(text: str) -> _Section:
    paragraphs = tuple(p.strip() for p in re.split(r"\n\s*\n", text) if p.strip())
    return _Section(heading=None, paragraphs=paragraphs)


def parse_markdown_sections(text: str) -> list[_Section]:
    sections: list[_Section] = []
    heading_stack: list[tuple[int, str]] = []
    heading: str | None = None
    paragraphs: list[str] = []
    buffer: list[str] = []
    fence: str | None = None

    def flush_paragraph() -> None:
        if any(line.strip() for line in buffer):
            paragraphs.append("\n".join(buffer).strip("\n"))
        buffer.clear()

    def flush_section() -> None:
        flush_paragraph()
        if paragraphs:
            sections.append(_Section(heading=heading, paragraphs=tuple(paragraphs)))
            paragraphs.clear()

    for line in text.split("\n"):
        if fence is not None:
            buffer.append(line)
            stripped = line.strip()
            if stripped.startswith(fence) and set(stripped) == {fence[0]}:
                fence = None
                flush_paragraph()  # a code block is one paragraph
            continue

        if match := _FENCE_OPEN.match(line):
            flush_paragraph()
            fence = match.group(1)
            buffer.append(line)
            continue

        if match := _ATX_HEADING.match(line):
            flush_section()
            level = len(match.group(1))
            title = (match.group(2) or "").strip()
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            if title:
                heading_stack.append((level, title))
            heading = HEADING_SEPARATOR.join(t for _, t in heading_stack) or None
            continue

        if line.strip():
            buffer.append(line)
        else:
            flush_paragraph()

    flush_section()
    return sections


def _pack_section(paragraphs: tuple[str, ...], size: int, overlap: int) -> list[str]:
    chunks: list[str] = []
    current = ""
    for paragraph in paragraphs:
        for index, piece in enumerate(_split_oversized(paragraph, size)):
            separator = "\n\n" if index == 0 else " "
            if not current:
                current = piece
            elif len(current) + len(separator) + len(piece) <= size:
                current = f"{current}{separator}{piece}"
            else:
                chunks.append(current)
                tail = _overlap_tail(current, overlap)
                current = f"{tail}{separator}{piece}" if tail else piece
    if current:
        chunks.append(current)
    return chunks


def _split_oversized(paragraph: str, size: int) -> list[str]:
    if len(paragraph) <= size:
        return [paragraph]
    pieces: list[str] = []
    for group in _pack_units(_cut(paragraph, _SENTENCE_BOUNDARY), size):
        if len(group.strip()) <= size:
            pieces.append(group.strip())
            continue
        for words in _pack_units(_WORD.findall(group), size):
            piece = words.strip()
            if len(piece) <= size:
                pieces.append(piece)
            else:  # one unbroken token longer than a chunk
                pieces.extend(piece[i : i + size] for i in range(0, len(piece), size))
    return [piece for piece in pieces if piece]


def _cut(text: str, boundary: re.Pattern[str]) -> list[str]:
    """Split `text` after each boundary match, keeping every character."""
    units: list[str] = []
    start = 0
    for match in boundary.finditer(text):
        units.append(text[start : match.end()])
        start = match.end()
    if start < len(text):
        units.append(text[start:])
    return units


def _pack_units(units: list[str], size: int) -> list[str]:
    """Concatenate consecutive units while the (right-stripped) result fits in `size`."""
    groups: list[str] = []
    current = ""
    for unit in units:
        if current and len((current + unit).rstrip()) > size:
            groups.append(current)
            current = unit
        else:
            current += unit
    if current:
        groups.append(current)
    return groups


def _overlap_tail(text: str, overlap: int) -> str:
    if overlap == 0:
        return ""
    start = len(text) - overlap
    if start <= 0:
        return text
    while start < len(text) and not text[start - 1].isspace():
        start += 1
    return text[start:].strip()
